from typing import Optional, Tuple, Union, List

import torch
from torch import nn
from transformers.modeling_outputs import BaseModelOutputWithPastAndCrossAttentions


class HeadModelWithAction(nn.Module):
    """
    在语言模型 (LLM) 外包一层“动作条件注入”。

    核心思路：
    1. 先把 action 向量通过 `action_linear` 投影到 token embedding 空间。
    2. 在时序结构中的固定 token 位置（每个动态段起始 token）加上 action embedding。
    3. 再调用原始 LLM 做训练或自回归生成。

    这个类不改 LLM 的内部结构，只改输入 embeddings，因此和底层 LLM 解耦。
    """

    def __init__(self, llm, action_dim, prelude_tokens_num, tokens_num_per_dyna, context, segment_length, model_type='llama',
                 reward_prediction=False, action_recon=None, **kwargs):
        """
        Args:
            llm:
                底层自回归模型（如 LLaMA / GPT2 的 CausalLM）。
            action_dim:
                单步动作向量维度 D_action（例如 7）。
            prelude_tokens_num:
                prelude 区域 token 数（不含最后拼接细节时序中动态部分）。
                在本项目里通常是:
                context_length * (tokens_per_ctx + 1) - 1
            tokens_num_per_dyna:
                每个未来帧（dynamics frame）对应多少个动态 token。
            context:
                条件历史帧数量（context_length）。
            segment_length:
                训练片段总帧数（包含 context + future）。
            model_type:
                'llama' 或 'gpt2'，用于选择 embedding 接口。
            reward_prediction:
                是否同时预测 reward（附加头）。
            action_recon:
                若非 None，则加动作重建损失，数值作为损失权重。
        """
        #              prelude                          dyna
        #                 |                              |
        # ([0:255] scf [0:255])         sdf [0:15] sdf [0:15]
        # action[0]     action[1]        action[2]     action[3]
        # reward[0]     reward[1]        reward[2]     reward[3]
        #                                reward_pred[0] reward_pred[1]
        super().__init__()

        self.llm = llm
        self.action_dim = action_dim
        self.prelude_tokens_num = prelude_tokens_num
        self.tokens_num_per_dyna = tokens_num_per_dyna
        self.context = context
        self.segment_length = segment_length
        self.model_type = model_type
        self.token_for_sdf = llm.config.vocab_size - 1  # the last token is used for sdf
        self.reward_prediction = reward_prediction
        self.action_recon = action_recon

        # 根据底层模型类型读取 embedding 维度。
        if self.model_type == 'llama':
            embed_dim = llm.config.hidden_size
        elif self.model_type == 'gpt2':
            embed_dim = llm.config.n_embd
        else:
            raise ValueError(f"model_type {self.model_type} is not supported.")

        # 把动作向量 [B, T, action_dim] 投影到 token embedding 维度 [B, T, embed_dim]。
        self.action_linear = nn.Linear(action_dim, embed_dim)

        # 采用 0 初始化，保证刚开始训练时“动作分支不扰动原模型”。
        nn.init.zeros_(self.action_linear.weight)
        nn.init.zeros_(self.action_linear.bias)

        # 可选 reward 头：从隐藏状态回归标量 reward。
        if self.reward_prediction:
            self.reward_linear = nn.Linear(embed_dim, 1)

        # 可选动作重建头：从隐藏状态重建动作（用于额外监督）。
        if self.action_recon:
            self.action_recon_linear = nn.Linear(embed_dim, action_dim)

    def get_input_embeddings(self, input_ids):
        """
        把 token ids -> token embeddings。

        Args:
            input_ids: [B, L]
        Returns:
            inputs_embeds: [B, L, H]
        """
        if self.model_type == 'llama':
            inputs_embeds = self.llm.get_input_embeddings()(input_ids)
        elif self.model_type == 'gpt2':
            inputs_embeds = self.llm.wte(input_ids)
        else:
            raise ValueError(f"model_type {self.model_type} is not supported.")
        return inputs_embeds

    @torch.no_grad()
    def generate(
        self,
        inputs_token,
        do_sample=True,
        temperature=1.0,
        top_k=100,
        max_new_tokens=None,
        pad_token_id=50256,
        action: Optional[torch.FloatTensor] = None,  # B,T,D
    ):
        """
        自回归生成（动作条件版）。

        Args:
            inputs_token:
                初始 token 序列，shape [B, L0]。
            do_sample/temperature/top_k:
                传给底层 `llm.generate` 的采样参数。
            max_new_tokens:
                总共要新增的 token 数（不含内部补的末尾 sdf token）。
            pad_token_id:
                给 HF generate 的 pad token，主要用于抑制 warning。
            action:
                动作序列 [B, T, D_action]，T 通常等于 segment_length。

        Returns:
            reward_prediction=False:
                generated tokens [B, L0 + max_new_tokens]
            reward_prediction=True:
                (generated tokens, reward)；reward shape [B, segment_length-context]
        """
        #                   prelude                                                 prediction
        #                    |                                                          |
        # ([0:255] scf     [0:255]) sdf             [0:15] sdf     [0:15] sdf   [0:15] sdf    [0:15] sdf(last one discarded)\
        # action[0]        action[1]              action[2]     action[3]
        device = inputs_token.device
        # 每个 dynamics 小步要生成多少 token（不含随后手工拼接的 sdf token）。
        token_per_dyna = ((max_new_tokens + 1) // (self.segment_length - self.context)) - 1
        B, T = inputs_token.size()
        # action_embeds: [B, T, H]
        action_embeds = self.action_linear(action)
        # inputs_embeds: [B, L, H]
        inputs_embeds = self.get_input_embeddings(inputs_token)
        rewards = []

        for i in range(self.segment_length - self.context):
            # 取第 i 个未来步对应的注入位置（每步间隔 tokens_num_per_dyna + 1，其中 +1 是 sdf token）。
            # 这里动作索引用 i + context - 1，等价于“丢掉最前 context-1 个动作”后对齐未来段。
            inputs_embeds[:, self.prelude_tokens_num + i *
                          (self.tokens_num_per_dyna + 1), :] += action_embeds[:, i + self.context - 1, :]

            if self.reward_prediction:
                # !TODO: bug fix, currently not used
                # !See line 298-313 in mbrl/video_predictor.py for correct reward prediction
                result = self.llm.generate(
                    inputs_embeds=inputs_embeds,
                    do_sample=do_sample,
                    temperature=temperature,
                    pad_token_id=pad_token_id,
                    top_k=top_k,
                    use_cache=True,
                    max_new_tokens=token_per_dyna,
                    return_dict_in_generate=True
                )
                predicted_token = result.sequences
                last_token_hidden_states = result.hidden_states[-1]
                last_layer_states = last_token_hidden_states[-1]
                rewards.append(self.reward_linear(last_layer_states).squeeze(-1))
            else:
                predicted_token = self.llm.generate(
                    inputs_embeds=inputs_embeds,
                    do_sample=do_sample,
                    temperature=temperature,
                    pad_token_id=pad_token_id,
                    top_k=top_k,
                    use_cache=True,
                    max_new_tokens=token_per_dyna,
                    return_dict_in_generate=False
                )
            # 手工在每个 dynamics chunk 末尾补一个 sdf token，保持序列结构与训练一致。
            predicted_token = (torch.concat([predicted_token, (torch.ones(B) * self.token_for_sdf).unsqueeze(1).to(device)], dim=1)
                               .to(predicted_token.dtype))
            # 把新生成 token 继续拼回输入，供下一轮迭代生成。
            inputs_embeds = torch.concat([inputs_embeds, self.get_input_embeddings(predicted_token)], dim=1)
            inputs_token = torch.concat([inputs_token, predicted_token], dim=1)

        assert inputs_token.size(1) == T + max_new_tokens + 1  # +1 for the last token
        assert len(rewards) == 0 or len(rewards) == self.segment_length - self.context
        if self.reward_prediction:
            reward = torch.stack(rewards, dim=1).squeeze(-1)
            return inputs_token[:, :-1], reward  # B, segment-context
        return inputs_token[:, :-1]  # the last token(sdf) is not used

    @torch.no_grad()
    def generate_without_action(
        self,
        inputs_token,
        do_sample=True,
        temperature=1.0,
        top_k=100,
        max_new_tokens=None,
    ):
        """
        无动作条件的生成路径（调试/对照用途）。

        Args:
            inputs_token: [B, L0]
            max_new_tokens: 总新增 token 数
        Returns:
            [B, L0 + max_new_tokens]
        """
        #                   prelude                                                 prediction
        #                    |                                                          |
        # ([0:255] scf [0:255] scf [0:255]) sdf             [0:15] sdf     [0:15] sdf   [0:15] sdf    [0:15] sdf(last one discarded)
        device = inputs_token.device
        token_per_dyna = ((max_new_tokens + 1) // (self.segment_length - self.context)) - 1
        B, T = inputs_token.size()
        for i in range(self.segment_length - self.context):
            inputs_embeds = self.get_input_embeddings(inputs_token)
            predicted_token = self.llm.generate(
                inputs_embeds=inputs_embeds,
                do_sample=do_sample,
                temperature=temperature,
                top_k=top_k,
                max_new_tokens=token_per_dyna
            )
            inputs_token = torch.concat([inputs_token, predicted_token,
                                         (torch.ones(B) * self.token_for_sdf).unsqueeze(1).to(device)], dim=1).to(torch.int64)

        assert inputs_token.size(1) == T + max_new_tokens + 1  # +1 for the last token
        return inputs_token[:, :-1]  # the last token(sdf) is not used

    # input: tokens + action(B,T,D)
    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        action: Optional[torch.FloatTensor] = None,  # B,T,D
    ) -> Union[Tuple, BaseModelOutputWithPastAndCrossAttentions]:
        """
        训练前向（teacher forcing）。

        Args:
            input_ids: [B, L]
            attention_mask: [B, L] or None
            labels: [B, L]
            position_ids: [B, L] or None
            action: [B, T, D_action]

        Returns:
            reward_prediction=False:
                HF CausalLM 输出对象（含 loss/logits）
            reward_prediction=True:
                (输出对象, reward_pred)，其中 reward_pred shape [B, segment_length-context, 1]
        """

        #              prelude                                                      dyna
        #                 |                                                          |
        # ([0:255] scf [0:255] scf [0:255])     (sdf+action[0]->[0:15]) (sdf+action[1]->[0:15]) (sdf+action[2]->[0:15])
        # [0:255]  -> [0:255]
        #  +
        # action
        #                                                            r0                    r1                       r2

        inputs_embeds = self.get_input_embeddings(input_ids)
        # action_embeds: [B, T, H]
        action_embeds = self.action_linear(action)
        # 只保留与未来 token 对齐的动作片段。
        action_embeds = action_embeds[:, self.context - 1: -1, :]
        new_inputs_embeds = inputs_embeds.clone()
        # 每个未来步的注入起点 index。
        start_index = self.prelude_tokens_num + \
            torch.arange(self.segment_length - self.context) * (self.tokens_num_per_dyna + 1)
        # 把动作 embedding 加到对应 token 位置上。
        new_inputs_embeds[:, start_index, :] += action_embeds

        # 用注入后的 embedding 走原始 LLM。
        x = self.llm(
            input_ids=None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=new_inputs_embeds,
            labels=labels,
            output_hidden_states=self.reward_prediction or self.action_recon,
        )

        if self.action_recon:
            # 动作重建头：从隐藏状态恢复动作，作为额外正则监督。
            hidden_states = x.hidden_states[-1]
            hidden_action_recon_states = hidden_states[:, self.prelude_tokens_num:]
            action_recon = self.action_recon_linear(
                hidden_action_recon_states).reshape(-1, self.segment_length - self.context, (self.tokens_num_per_dyna + 1), self.action_dim)
            action_recon_loss = nn.functional.mse_loss(
                action_recon, action[:, self.context - 1:-1].unsqueeze(-2).repeat(1, 1, self.tokens_num_per_dyna + 1, 1))
            self.action_recon_loss = action_recon_loss
            x.loss += self.action_recon * action_recon_loss

        if self.reward_prediction:
            hidden_states = x.hidden_states[-1]
            # see diagram above
            # reward token 在每个未来步的末尾位置。
            reward_start_index = start_index + self.tokens_num_per_dyna
            hidden_reward_states = hidden_states[:, reward_start_index, :]
            reward_pred = self.reward_linear(hidden_reward_states)
            return x, reward_pred  # B, segment-context
        return x

from typing import Optional, Tuple, Union

import torch
from torch import nn
from transformers.modeling_outputs import BaseModelOutputWithPastAndCrossAttentions


class HeadModelWithText(nn.Module):
    """
    在语言模型 (LLM) 外包一层“文本条件注入”。

    与动作条件版的总体机制一致：
    - 先把文本 embedding 投影到 token embedding 空间；
    - 再把该向量注入到每个 dynamics 起始 token 的 embedding 上；
    - 最后调用底层 LLM 做训练或生成。

    这里的文本输入是“离线预编码后的向量”，形状为 [B, D_text]。
    """

    def __init__(
        self,
        llm,
        text_embed_dim,
        prelude_tokens_num,
        tokens_num_per_dyna,
        context,
        segment_length,
        model_type="llama",
        reward_prediction=False,
        **kwargs,
    ):
        """
        Args:
            llm:
                底层自回归模型（LLaMA/GPT2 的 CausalLM）。
            text_embed_dim:
                离线文本向量维度 D_text（例如 BERT-base 的 768）。
            prelude_tokens_num:
                prelude 区域 token 数，用于定位 dynamics 注入起点。
            tokens_num_per_dyna:
                每个未来帧对应多少动态 token。
            context:
                历史帧数量 context_length。
            segment_length:
                片段总帧数（context + future）。
            model_type:
                'llama' 或 'gpt2'。
            reward_prediction:
                是否开启 reward 预测头。
        """
        super().__init__()

        self.llm = llm
        self.text_embed_dim = text_embed_dim
        self.prelude_tokens_num = prelude_tokens_num
        self.tokens_num_per_dyna = tokens_num_per_dyna
        self.context = context
        self.segment_length = segment_length
        self.model_type = model_type
        self.token_for_sdf = llm.config.vocab_size - 1
        self.reward_prediction = reward_prediction

        # 根据底层模型类型确定隐藏维度 H。
        if self.model_type == "llama":
            embed_dim = llm.config.hidden_size
        elif self.model_type == "gpt2":
            embed_dim = llm.config.n_embd
        else:
            raise ValueError(f"model_type {self.model_type} is not supported.")

        # 文本向量投影层： [B, D_text] -> [B, H]
        self.text_linear = nn.Linear(text_embed_dim, embed_dim)
        # 0 初始化，开始时尽量不扰动原模型。
        nn.init.zeros_(self.text_linear.weight)
        nn.init.zeros_(self.text_linear.bias)

        # 可选 reward 头。
        if self.reward_prediction:
            self.reward_linear = nn.Linear(embed_dim, 1)

    def get_input_embeddings(self, input_ids):
        """
        token ids -> token embeddings。

        Args:
            input_ids: [B, L]
        Returns:
            [B, L, H]
        """
        if self.model_type == "llama":
            return self.llm.get_input_embeddings()(input_ids)
        if self.model_type == "gpt2":
            return self.llm.wte(input_ids)
        raise ValueError(f"model_type {self.model_type} is not supported.")

    def _validate_text(self, text_embeds: Optional[torch.FloatTensor]):
        """
        校验文本条件输入格式是否正确。

        期望：
            text_embeds: [B, D_text]
        """
        if text_embeds is None:
            raise ValueError("text_embeds is required for HeadModelWithText.")
        if text_embeds.ndim != 2:
            raise ValueError(f"text_embeds must be [B, D], got shape={tuple(text_embeds.shape)}")

    @torch.no_grad()
    def generate(
        self,
        inputs_token,
        do_sample=True,
        temperature=1.0,
        top_k=100,
        max_new_tokens=None,
        pad_token_id=50256,
        text_embeds: Optional[torch.FloatTensor] = None,  # [B, D]
    ):
        """
        自回归生成

    把当前 token 序列转成 inputs_embeds
    对每个未来时间步：
      - 在该步起点 token 位置注入条件（action 或 text）
      - 调底层 llm.generate 生成这一段未来 token
      - 把新 token 拼回输入，进入下一步
    最后返回完整生成序列（去掉最后多补的 sdf）

        Args:
            inputs_token: 初始 token 序列 [B, L0]
            do_sample/temperature/top_k: 采样参数
            max_new_tokens: 总新增 token 数
            pad_token_id: 传给 HF generate 的 pad id
            text_embeds: 离线文本向量 [B, D_text]

        Returns:
            reward_prediction=False:
                generated tokens [B, L0 + max_new_tokens]
            reward_prediction=True:
                (generated tokens, reward)，reward shape [B, segment_length-context]
        """
        self._validate_text(text_embeds)

        device = inputs_token.device
        # 每个 dynamics 小步生成 token 数（不含后续手工补的 sdf）。
        token_per_dyna = ((max_new_tokens + 1) // (self.segment_length - self.context)) - 1
        B, T = inputs_token.size()

        # [B, D_text] -> [B, H]
        text_embeds = self.text_linear(text_embeds)
        # [B, L, H]
        inputs_embeds = self.get_input_embeddings(inputs_token)
        rewards = []

        for i in range(self.segment_length - self.context):
            # 当前未来步对应注入位置（每步间隔 tokens_num_per_dyna + 1）。
            start_idx = self.prelude_tokens_num + i * (self.tokens_num_per_dyna + 1)
            # 该步注入同一个文本向量（按 batch 对齐）。
            inputs_embeds[:, start_idx, :] += text_embeds

            if self.reward_prediction:
                result = self.llm.generate(
                    inputs_embeds=inputs_embeds,
                    do_sample=do_sample,
                    temperature=temperature,
                    pad_token_id=pad_token_id,
                    top_k=top_k,
                    use_cache=True,
                    max_new_tokens=token_per_dyna,
                    return_dict_in_generate=True,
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
                    return_dict_in_generate=False,
                )

            # 在每个 dynamics chunk 尾部补 sdf token，维持 token 序列结构一致。
            predicted_token = (
                torch.concat(
                    [predicted_token, (torch.ones(B) * self.token_for_sdf).unsqueeze(1).to(device)],
                    dim=1,
                ).to(predicted_token.dtype)
            )
            # 拼回序列继续滚动生成。
            inputs_embeds = torch.concat([inputs_embeds, self.get_input_embeddings(predicted_token)], dim=1)
            inputs_token = torch.concat([inputs_token, predicted_token], dim=1)

        assert inputs_token.size(1) == T + max_new_tokens + 1
        assert len(rewards) == 0 or len(rewards) == self.segment_length - self.context
        if self.reward_prediction:
            reward = torch.stack(rewards, dim=1).squeeze(-1)
            return inputs_token[:, :-1], reward
        return inputs_token[:, :-1]

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        text_embeds: Optional[torch.FloatTensor] = None,  # [B, D]
    ) -> Union[Tuple, BaseModelOutputWithPastAndCrossAttentions]:
        """
        训练前向（teacher forcing）。

        Args:
            input_ids: [B, L]
            attention_mask: [B, L] or None
            labels: [B, L]
            position_ids: [B, L] or None
            text_embeds: [B, D_text]

        Returns:
            reward_prediction=False:
                HF CausalLM 输出对象（含 loss/logits）
            reward_prediction=True:
                (输出对象, reward_pred)
        """
        self._validate_text(text_embeds)

        # 原始 token embedding，shape [B, L, H]
        inputs_embeds = self.get_input_embeddings(input_ids)
        # 文本投影到隐藏维度，shape [B, H]
        text_embeds = self.text_linear(text_embeds)

        new_inputs_embeds = inputs_embeds.clone()
        # 每个未来步对应的注入起点 index。
        start_index = self.prelude_tokens_num + torch.arange(
            self.segment_length - self.context, device=new_inputs_embeds.device
        ) * (self.tokens_num_per_dyna + 1)
        # 广播后把文本向量加到所有未来步起点 token。
        new_inputs_embeds[:, start_index, :] += text_embeds.unsqueeze(1)

        # 走底层 LLM 前向。
        x = self.llm(
            input_ids=None,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=new_inputs_embeds,
            labels=labels,
            output_hidden_states=self.reward_prediction,
        )

        if self.reward_prediction:
            hidden_states = x.hidden_states[-1]
            # 每个未来步的 reward 读取位置在该步动态 token 末尾。
            reward_start_index = start_index + self.tokens_num_per_dyna
            hidden_reward_states = hidden_states[:, reward_start_index, :]
            reward_pred = self.reward_linear(hidden_reward_states)
            return x, reward_pred
        return x

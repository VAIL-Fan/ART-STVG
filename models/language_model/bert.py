from torch import nn

from transformers import RobertaModel, RobertaTokenizerFast


class Roberta(nn.Module):
    def __init__(self, name, outdim, freeze=False, pretrained=None, tokenizer=None) -> None:
        super().__init__()
        pretrained = pretrained or name
        self.body = RobertaModel.from_pretrained(pretrained)
        self.tokenizer = RobertaTokenizerFast.from_pretrained(tokenizer or pretrained)

        if freeze:
            for p in self.body.parameters():
                p.requires_grad_(False)

        config = self.body.config
        self.resizer = FeatureResizer(
            input_feat_size=config.hidden_size,
            output_feat_size=outdim,
            dropout=0.1,
        )

    def forward(self, texts, device):
        tokenized = self.tokenizer.batch_encode_plus(texts,
                        padding="longest", return_tensors="pt").to(device)
        encoded_text = self.body(**tokenized)
        text_cls = encoded_text.pooler_output


        text_memory = encoded_text.last_hidden_state.transpose(0, 1)

        text_attention_mask = tokenized.attention_mask.ne(1).bool()


        text_memory_resized = self.resizer(text_memory)
        text_cls_resized = self.resizer(text_cls)

        return (text_attention_mask, text_memory_resized, text_memory), text_cls_resized


class FeatureResizer(nn.Module):
    def __init__(self, input_feat_size, output_feat_size, dropout, do_ln=True):
        super().__init__()
        self.do_ln = do_ln

        self.fc = nn.Linear(input_feat_size, output_feat_size, bias=True)
        self.layer_norm = nn.LayerNorm(output_feat_size, eps=1e-12)
        self.dropout = nn.Dropout(dropout)

    def forward(self, encoder_features):
        x = self.fc(encoder_features)
        if self.do_ln:
            x = self.layer_norm(x)
        output = self.dropout(x)
        return output

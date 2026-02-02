
import torch, torch.nn as nn

class SelfAttention(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.W = nn.Linear(hidden, hidden)
        self.v = nn.Linear(hidden, 1, bias=False)

    def forward(self, H):
        scores = self.v(torch.tanh(self.W(H))).squeeze(-1)
        alpha = torch.softmax(scores, dim=1)
        context = (H * alpha.unsqueeze(-1)).sum(1)
        return context, alpha

class LSTMAttention(nn.Module):
    def __init__(self, input_dim, hidden, horizon):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, batch_first=True)
        self.attn = SelfAttention(hidden)
        self.fc = nn.Linear(hidden, horizon)

    def forward(self, x):
        H,_ = self.lstm(x)
        context, alpha = self.attn(H)
        return self.fc(context), alpha

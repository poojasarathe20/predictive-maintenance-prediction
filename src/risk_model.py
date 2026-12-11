
import torch
import torch.nn as nn


class FailureRiskLSTM(nn.Module):
    """
    LSTM model for predicting whether an engine
    will fail within the next 30 cycles.
    """

    def __init__(
        self,
        input_size,
        hidden_size=64,
        num_layers=2,
        dropout=0.2
    ):
        super(FailureRiskLSTM, self).__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )

        self.dropout = nn.Dropout(dropout)

        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):

        # Extract sequential sensor patterns
        output, (hidden, cell) = self.lstm(x)

        # Use the final time-step representation
        last_output = output[:, -1, :]

        last_output = self.dropout(last_output)

        # Return raw classification logits
        risk_logits = self.fc(last_output)

        return risk_logits.squeeze(1)

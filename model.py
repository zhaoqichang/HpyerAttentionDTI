# -*- coding: utf-8 -*-
"""
@Time:Created on 2020/8/23 10:10
@author: Qichang Zhao
@Filename: model.py
@Software: PyCharm
"""

import torch
import torch.nn as nn

from hyperparameter import DRUG_MAX_LENGTH, PROTEIN_MAX_LENGTH


class AttentionDTI(nn.Module):
    def __init__(self, hp, protein_MAX_LENGH=PROTEIN_MAX_LENGTH,
                 drug_MAX_LENGH=DRUG_MAX_LENGTH):
        super().__init__()
        self.dim = hp.char_dim
        c1, c2, c3 = hp.conv_channels
        self.drug_MAX_LENGH = drug_MAX_LENGH
        self.drug_kernel = hp.drug_kernel
        self.protein_MAX_LENGH = protein_MAX_LENGH
        self.protein_kernel = hp.protein_kernel

        self.protein_embed = nn.Embedding(26, self.dim, padding_idx=0)
        self.drug_embed = nn.Embedding(65, self.dim, padding_idx=0)
        self.Drug_CNNs = nn.Sequential(
            nn.Conv1d(self.dim, c1, kernel_size=self.drug_kernel[0]),
            nn.ReLU(),
            nn.Conv1d(c1, c2, kernel_size=self.drug_kernel[1]),
            nn.ReLU(),
            nn.Conv1d(c2, c3, kernel_size=self.drug_kernel[2]),
            nn.ReLU(),
        )
        self.Protein_CNNs = nn.Sequential(
            nn.Conv1d(self.dim, c1, kernel_size=self.protein_kernel[0]),
            nn.ReLU(),
            nn.Conv1d(c1, c2, kernel_size=self.protein_kernel[1]),
            nn.ReLU(),
            nn.Conv1d(c2, c3, kernel_size=self.protein_kernel[2]),
            nn.ReLU(),
        )
        self.Drug_max_pool = nn.MaxPool1d(drug_MAX_LENGH - sum(self.drug_kernel) + 3)
        self.Protein_max_pool = nn.MaxPool1d(protein_MAX_LENGH - sum(self.protein_kernel) + 3)
        self.attention_layer = nn.Linear(c3, c3)
        self.protein_attention_layer = nn.Linear(c3, c3)
        self.drug_attention_layer = nn.Linear(c3, c3)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.leaky_relu = nn.LeakyReLU(negative_slope=0.01)
        self.dropout1 = nn.Dropout(hp.FC_Dropout)
        self.dropout2 = nn.Dropout(hp.FC_Dropout)
        self.dropout3 = nn.Dropout(hp.FC_Dropout)
        self.fc1 = nn.Linear(2 * c3, 1024)
        self.fc2 = nn.Linear(1024, 1024)
        self.fc3 = nn.Linear(1024, 512)
        self.out = nn.Linear(512, 2)

    def forward(self, drug, protein):
        drug_conv = self.Drug_CNNs(self.drug_embed(drug).transpose(1, 2))
        protein_conv = self.Protein_CNNs(self.protein_embed(protein).transpose(1, 2))

        # Eqs. (1)-(3): addition keeps the feature dimension at f, so W_a is f x f.
        drug_att = self.relu(self.drug_attention_layer(drug_conv.transpose(1, 2)))
        protein_att = self.relu(self.protein_attention_layer(protein_conv.transpose(1, 2)))
        attention = self.relu(self.attention_layer(
            drug_att.unsqueeze(2) + protein_att.unsqueeze(1)
        ))

        # Eqs. (4)-(5): average over the positions of the other sequence.
        drug_weight = self.sigmoid(attention.mean(dim=2).transpose(1, 2))
        protein_weight = self.sigmoid(attention.mean(dim=1).transpose(1, 2))

        # Eq. (7) uses protein features in both terms to match the protein positions.
        drug_conv = 0.5 * drug_conv + drug_conv * drug_weight
        protein_conv = 0.5 * protein_conv + protein_conv * protein_weight
        drug_vector = self.Drug_max_pool(drug_conv).squeeze(2)
        protein_vector = self.Protein_max_pool(protein_conv).squeeze(2)

        pair = torch.cat([drug_vector, protein_vector], dim=1)
        fully1 = self.dropout1(self.leaky_relu(self.fc1(pair)))
        fully2 = self.dropout2(self.leaky_relu(self.fc2(fully1)))
        fully3 = self.dropout3(self.leaky_relu(self.fc3(fully2)))
        return self.out(fully3)

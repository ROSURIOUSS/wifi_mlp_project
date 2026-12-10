import pandas as pd


def calculate_expected(df):
    result = (
        (df["Download"] >= 45)
        & (df["Upload"] >= 6)
        & (df["PacketLoss"] <= 3.0)
    )
    return result.astype(int).rename("Expected")

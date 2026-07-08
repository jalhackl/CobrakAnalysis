import numpy as np
import pandas as pd

def compute_compartment_advantage_multi(df, 
    merge_keys = [
        "growth", "glycolysis_dG0", "respiration_dG0",
        "overflow_dG0", "transport_dG0", "atp_scenario"
    ]):
    comp   = df[df["compartment_scenario"] == "comp"].copy()
    nocomp = df[df["compartment_scenario"] == "nocomp"].copy()

    comp   = comp.rename(columns={"ATP_Consumption": "ATP_comp"})
    nocomp = nocomp.rename(columns={"ATP_Consumption": "ATP_nocomp"})


    merged = pd.merge(comp, nocomp, on=merge_keys, suffixes=("_comp", "_nocomp"))
    merged = merged.dropna(subset=["ATP_comp", "ATP_nocomp"])
    merged["advantage"] = merged["ATP_comp"] - merged["ATP_nocomp"]
    return merged


def slice_df(df, fix_dict):
    result = df.copy()
    for col, val in fix_dict.items():
        result = result[result[col] == val]
    return result
import numpy as np
import pandas as pd
import pickle
import seaborn as sns
import matplotlib.pyplot as plt
from collections import defaultdict

from analysis_helpers import compute_compartment_advantage_multi, slice_df

def plot_advantage_heatmap_multi(
    adv_df,
    axis_dG0="transport_dG0",
    fix_dG0=None,
    title=None,
    remove_axis_from_fix=True,
):
    if fix_dG0 is None:
        fix_dG0 = {}

    if remove_axis_from_fix:
        fix_dG0 = fix_dG0.copy()
        fix_dG0.pop(axis_dG0, None)

    sub = slice_df(adv_df, fix_dG0)

    for scenario, grp in sub.groupby("atp_scenario"):
        pivot = grp.pivot_table(index=axis_dG0, columns="growth", values="advantage", aggfunc="mean")
        pivot = pivot.reindex(index=sorted(pivot.index), columns=sorted(pivot.columns))

        plt.figure(figsize=(8, 5))
        sns.heatmap(
            pivot,
            annot=True,
            fmt=".4f",
            cmap="RdBu_r",
            center=0,
            linewidths=0.5,
            cbar_kws={"label": "Advantage", "shrink": 0.8},
        )

        fixed_label = ", ".join(f"{k}={v}" for k, v in fix_dG0.items())
        plt.title(f"Compartment Advantage\nATP scenario: {scenario} | Fixed: {fixed_label}")
        plt.xlabel("Growth rate")
        plt.ylabel(axis_dG0)
        plt.tight_layout()
        plt.show()


def plot_atp_vs_growth_multi(
    df,
    axis_dG0="transport_dG0",
    fix_dG0=None,
    scenario_filter=None,
    title=None,
    remove_axis_from_fix=True,
    ):
    if fix_dG0 is None:
        fix_dG0 = {}

    if remove_axis_from_fix:
        fix_dG0 = fix_dG0.copy()
        fix_dG0.pop(axis_dG0, None)

    sub = slice_df(df, fix_dG0)
    if scenario_filter:
        sub = sub[sub["scenario"] == scenario_filter]
    plt.figure(figsize=(9, 6))
    for scenario in sorted(sub["scenario"].unique()):
        sc_sub = sub[sub["scenario"] == scenario].sort_values("growth")
        for dg0_val in sorted(sc_sub[axis_dG0].unique()):
            dg0_sub = sc_sub[sc_sub[axis_dG0] == dg0_val]
            label = f"{scenario} {axis_dG0}={dg0_val}"
            plt.plot(dg0_sub["growth"], dg0_sub["ATP_Consumption"],
                     marker="o", markersize=4, label=label, alpha=0.7)
    fixed_label = ", ".join(f"{k}={v}" for k, v in fix_dG0.items())
    plt.xlabel("Growth rate")
    plt.ylabel("ATP Consumption")
    plt.title(title or f"ATP Consumption vs Growth\nFixed: {fixed_label}")
    plt.legend(fontsize=7, ncol=2, loc="upper left", bbox_to_anchor=(1.02, 1))
    plt.tight_layout()
    plt.show()


def plot_flux_heatmap_multi(df, variable, axis_dG0="transport_dG0", fix_dG0=None, scenario_filter=None, remove_axis_from_fix=True):
    if fix_dG0 is None:
        fix_dG0 = {}
        
    if remove_axis_from_fix:
        fix_dG0 = fix_dG0.copy()
        fix_dG0.pop(axis_dG0, None)
        
    sub = slice_df(df, fix_dG0)
    if scenario_filter:
        sub = sub[sub["scenario"] == scenario_filter]
    pivot = sub.pivot_table(values=variable, index=axis_dG0, columns="growth", aggfunc="mean")
    pivot = pivot.sort_index().sort_index(axis=1)
    plt.figure(figsize=(6, 4))
    sns.heatmap(pivot, cmap="viridis", linewidths=0.5, cbar_kws={"label": variable}, mask=pivot.isna())
    fixed_label = ", ".join(f"{k}={v}" for k, v in fix_dG0.items())
    plt.title(f"{variable}\nFixed: {fixed_label}")
    plt.xlabel("Growth rate")
    plt.ylabel(axis_dG0)
    plt.tight_layout()
    plt.show()


def plot_flux_lines_multi(df, variable, axis_dG0="transport_dG0", fix_dG0=None, scenario_filter=None, remove_axis_from_fix=True):
    if fix_dG0 is None:
        fix_dG0 = {}
    if remove_axis_from_fix:
        fix_dG0 = fix_dG0.copy()
        fix_dG0.pop(axis_dG0, None)
    sub = slice_df(df, fix_dG0)
    if scenario_filter:
        sub = sub[sub["scenario"] == scenario_filter]
    plt.figure(figsize=(7, 5))
    for dg0_val in sorted(sub[axis_dG0].unique()):
        gsub = sub[sub[axis_dG0] == dg0_val]
        grouped = gsub.groupby("growth")[variable].mean().sort_index()
        plt.plot(grouped.index, grouped.values, marker="o", label=f"{axis_dG0} = {dg0_val}")
    fixed_label = ", ".join(f"{k}={v}" for k, v in fix_dG0.items())
    plt.title(f"{variable}\nFixed: {fixed_label}")
    plt.xlabel("Growth rate")
    plt.ylabel(variable)
    plt.legend(title=axis_dG0)
    plt.tight_layout()
    plt.show()


def plot_atp_adp_ratio_multi(df, axis_dG0="transport_dG0", fix_dG0=None, scenario_filter=None, remove_axis_from_fix=True):
    if fix_dG0 is None:
        fix_dG0 = {}
    if remove_axis_from_fix:
        fix_dG0 = fix_dG0.copy()
        fix_dG0.pop(axis_dG0, None)
    sub = slice_df(df, fix_dG0).copy()
    if scenario_filter:
        sub = sub[sub["scenario"] == scenario_filter]
    atp = np.exp(sub["x_ATP"].fillna(0))
    adp = np.exp(sub["x_ADP"].fillna(0))
    sub["ATP_ADP_ratio"] = atp / (adp + 1e-15)
    plt.figure(figsize=(9, 6))
    for dg0_val in sorted(sub[axis_dG0].unique()):
        dg0_sub = sub[sub[axis_dG0] == dg0_val].sort_values("growth")
        plt.plot(dg0_sub["growth"], dg0_sub["ATP_ADP_ratio"],
                 marker="o", markersize=4, label=f"{axis_dG0}={dg0_val}", alpha=0.7)
    fixed_label = ", ".join(f"{k}={v}" for k, v in fix_dG0.items())
    plt.xlabel("Growth rate")
    plt.ylabel("ATP/ADP ratio")
    plt.title(f"ATP/ADP Ratio vs Growth\nFixed: {fixed_label}")
    plt.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.show()


def plot_pairwise_advantage_heatmap(adv_df, y_dG0, x_dG0, fix_dG0=None, growth_filter=None):
    if fix_dG0 is None:
        fix_dG0 = {}
    sub = slice_df(adv_df, fix_dG0)
    if growth_filter is not None:
        sub = sub[sub["growth"] == growth_filter]
    for scenario, grp in sub.groupby("atp_scenario"):
        pivot = grp.pivot_table(index=y_dG0, columns=x_dG0, values="advantage", aggfunc="mean")
        pivot = pivot.reindex(index=sorted(pivot.index), columns=sorted(pivot.columns))
        plt.figure(figsize=(8, 5))
        sns.heatmap(pivot, annot=True, fmt=".4f", cmap="RdBu_r", center=0,
                    linewidths=0.5, cbar_kws={"label": "Advantage", "shrink": 0.8})
        fixed_label = ", ".join(f"{k}={v}" for k, v in fix_dG0.items())
        growth_label = f"growth={growth_filter}" if growth_filter else "all growth"
        plt.title(f"{y_dG0} x {x_dG0} Advantage\nATP: {scenario} | {growth_label} | Fixed: {fixed_label}")
        plt.xlabel(x_dG0)
        plt.ylabel(y_dG0)
        plt.tight_layout()
        plt.show()


def plot_pairwise_atp_heatmap(df, y_dG0, x_dG0, fix_dG0=None, growth_filter=None, scenario_filter=None):
    if fix_dG0 is None:
        fix_dG0 = {}
    sub = slice_df(df, fix_dG0)
    if growth_filter is not None:
        sub = sub[sub["growth"] == growth_filter]
    if scenario_filter:
        sub = sub[sub["scenario"] == scenario_filter]
    pivot = sub.pivot_table(index=y_dG0, columns=x_dG0, values="ATP_Consumption", aggfunc="mean")
    pivot = pivot.reindex(index=sorted(pivot.index), columns=sorted(pivot.columns))
    plt.figure(figsize=(8, 5))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="viridis",
                linewidths=0.5, cbar_kws={"label": "ATP Consumption", "shrink": 0.8})
    fixed_label = ", ".join(f"{k}={v}" for k, v in fix_dG0.items())
    growth_label = f"growth={growth_filter}" if growth_filter else "all growth"
    sc_label = f"scenario={scenario_filter}" if scenario_filter else "all scenarios"
    plt.title(f"ATP Consumption: {y_dG0} x {x_dG0}\n{growth_label} | {sc_label} | Fixed: {fixed_label}")
    plt.xlabel(x_dG0)
    plt.ylabel(y_dG0)
    plt.tight_layout()
    plt.show()
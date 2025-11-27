# Building full financial model for BioScan project using only data from the provided case (BioScan Case.pdf).
# Assumptions follow the case and some stated choices below. No external data used.
# This code will produce summary tables (revenue, costs, FCF) and sensitivity scenarios.
import pandas as pd
import numpy as np
import numpy_financial as npf
from math import isclose

# --- Assumptions (explicit) ---
assumptions = {
    "CapEx": 24_000_000,  # $24M Capex (pg2) MIGHT have a 10% to 15% contigency; is decision
    "Salvage": 4_000_000, # $4M estimate from case
    "Life": 5,
    "Depreciation_method": "straight-line",
    "Tax_rate": 0.25, # pg 3, indisputable
    "WACC": 0.10,
    "Leadership_threshold": 0.15, # MARR; leadership prefers >=15%
    "Launch_price_base": 70.0, # chosen base between $68-$72
    "Price_growth": 0.04, # chosen price growth rate 4% (mid 3-5%) -> change for sensitivity?
    "Volumes": [50_000, 250_000, 190_000, 80_000, 25_000], # years 1-5 sales volume (pg 2)
    "Component_cost_y1": 4.25, #
    "Component_cost_growth": 0.02,
    "Utilities_y1": 0.45,
    "Utilities_growth": 0.01,
    "Delivery_y1": 1.90, # base delivery cost (pg 2)
    "Delivery_growth": 0.02, # delivery cost growth rate (pg 2)
    "Labor_rate_y1": 32.0, # base labor rate (pg 2)
    "Labor_growth": 0.04, # labor cost growth rate (pg 2)
    "Workers_below_100k": 6, # worker hard thresholds
    "Workers_at_or_above_100k": 8,
    "Work_hours": 2080,
    "S_and_M": [100_000, 180_000, 40_000, 40_000, 0], # years 1-5
    "G_and_A_pct": 0.02, # 2% of sales revenue
    "Building_rent_low": 125_000,
    "Building_rent_high": 150_000,
    "Cannibalization_losses": [800_000, 400_000, 200_000, 0, 0], # years 1-5 (assume that the cannibalizaiton losses are a 1-1 hit on company finances)
    #"Cannibalization_losses": [0, 0, 0, 0, 0], # years 1-5
}

# --- Helper to build year-by-year schedule ---
years = [0,1,2,3,4,5]
n_years = assumptions["Life"]

def build_schedule(include_cannibal=False, include_building_rent=False, include_GA=True, price=assumptions["Launch_price_base"]):
    # initialize dataframe
    df = pd.DataFrame(index=years, columns=[
        "Units","Price","Revenue",
        "Component_cost_per_unit","Utilities_per_unit","Delivery_per_unit",
        "Total_components","Total_utilities","Total_delivery",
        "Workers","Labor_cost","S_and_M","G_and_A",
        "Total_OpCosts","Depreciation","EBIT","Tax","AfterTax_OI","OCF","CapEx","Salvage_aftertax","FCF"
    ], dtype=float)
    
    # Year 0 initialization
    df.loc[0, "Units"] = 0
    df.loc[0, "Price"] = np.nan
    df.loc[0, "Revenue"] = 0.0
    df.loc[0, "CapEx"] = -assumptions["CapEx"]
    df.loc[0, "Depreciation"] = 0.0
    df.loc[0, "FCF"] = -assumptions["CapEx"]
    
    # Precompute annual prices
    prices = []
    p = price
    for t in range(1, n_years+1):
        prices.append(p)
        p = p*(1+assumptions["Price_growth"])
    # fill years 1..5
    for i, t in enumerate(range(1, n_years+1)):
        units = assumptions["Volumes"][i]
        price_t = prices[i]
        revenue = units * price_t
        # per unit costs with growth
        comp = assumptions["Component_cost_y1"] * ((1+assumptions["Component_cost_growth"])**(t-1))
        util = assumptions["Utilities_y1"] * ((1+assumptions["Utilities_growth"])**(t-1))
        deliv = assumptions["Delivery_y1"] * ((1+assumptions["Delivery_growth"])**(t-1))
        # workers
        workers = assumptions["Workers_at_or_above_100k"] if units >= 100_000 else assumptions["Workers_below_100k"]
        labor_rate = assumptions["Labor_rate_y1"] * ((1+assumptions["Labor_growth"])**(t-1))
        labor_cost = workers * assumptions["Work_hours"] * labor_rate
        # totals
        total_comp = comp * units
        total_util = util * units
        total_deliv = deliv * units
        s_and_m = assumptions["S_and_M"][i]
        g_and_a = assumptions["G_and_A_pct"] * revenue if include_GA else 0.0
        # variable cost components (kept separate to avoid an opaque aggregated "other_var_costs")
        # total_comp, total_util and total_deliv are already calculated above and will be stored in the dataframe
        total_opcosts = total_comp + total_util + total_deliv + labor_cost + s_and_m + g_and_a
        # depreciation (straight-line)
        depreciation = (assumptions["CapEx"]-assumptions["Salvage"]) / assumptions["Life"]
        # cannibalization and building rent adjustments (affect revenue or OCF)
        cannibal = assumptions["Cannibalization_losses"][i] if include_cannibal else 0.0
        building_rent = assumptions["Building_rent_low"] if include_building_rent else 0.0
        
        # EBIT: revenue minus op costs minus depreciation minus cannibalization (cannibalization reduces other product revenue so treated as incremental loss)
        EBIT = revenue - total_opcosts - depreciation - cannibal - building_rent
        tax = EBIT * assumptions["Tax_rate"] if EBIT>0 else 0.0  # negative EBIT produces tax shield but taxes can't be negative here for simplicity
        aftertax_OI = EBIT - tax
        OCF = aftertax_OI + depreciation
        salvage_aftertax = assumptions["Salvage"] * (1-assumptions["Tax_rate"]) if t==assumptions["Life"] else 0.0
        # FCF = OCF - CapEx (CapEx only at year 0) + salvage in final year
        CapEx_flow = 0.0
        FCF = OCF + salvage_aftertax if t==assumptions["Life"] else OCF
        
        # populate
        df.loc[t, "Units"] = units
        df.loc[t, "Price"] = price_t
        df.loc[t, "Revenue"] = revenue
        df.loc[t, "Component_cost_per_unit"] = comp
        df.loc[t, "Utilities_per_unit"] = util
        df.loc[t, "Delivery_per_unit"] = deliv
        df.loc[t, "Total_components"] = total_comp
        df.loc[t, "Total_utilities"] = total_util
        df.loc[t, "Total_delivery"] = total_deliv
        df.loc[t, "Workers"] = workers
        df.loc[t, "Labor_cost"] = labor_cost
        df.loc[t, "S_and_M"] = s_and_m
        df.loc[t, "G_and_A"] = g_and_a
        df.loc[t, "Total_OpCosts"] = total_opcosts
        df.loc[t, "Depreciation"] = depreciation
        df.loc[t, "EBIT"] = EBIT
        df.loc[t, "Tax"] = tax
        df.loc[t, "AfterTax_OI"] = aftertax_OI
        df.loc[t, "OCF"] = OCF
        df.loc[t, "CapEx"] = CapEx_flow
        df.loc[t, "Salvage_aftertax"] = salvage_aftertax
        df.loc[t, "FCF"] = FCF
    
    # Year 0 already set. Ensure Year 5 includes salvage and that Year0 CapEx negative
    df.loc[0,"Depreciation"]=0.0
    df.loc[0,"EBIT"]=0.0
    df.loc[0,"Tax"]=0.0
    df.loc[0,"AfterTax_OI"]=0.0
    df.loc[0,"OCF"]=0.0
    df.loc[0,"Salvage_aftertax"]=0.0
    
    # Final FCF for year 0 is -CapEx (already set)
    return df

# Build base case: exclude cannibalization, exclude building rent, include G&A
base_df = build_schedule(include_cannibal=False, include_building_rent=False, include_GA=True, price=assumptions["Launch_price_base"])

# Build alternate cases for comparison
case_cannibal = build_schedule(include_cannibal=True, include_building_rent=False, include_GA=True, price=assumptions["Launch_price_base"])
case_building_rent = build_schedule(include_cannibal=False, include_building_rent=True, include_GA=True, price=assumptions["Launch_price_base"])
case_noGA = build_schedule(include_cannibal=False, include_building_rent=False, include_GA=False, price=assumptions["Launch_price_base"])

# Function to compute NPV and IRR
def npv_irr_from_fcf(df, rate):
    fcf = df["FCF"].values
    # ensure fcf length = 6 years 0..5
    npv = sum(fcf[t] / ((1+rate)**t) for t in range(len(fcf)))
    # IRR using numpy
    try:
        irr = npf.irr(fcf) # returns decimal
    except Exception:
        irr = np.nan
    return npv, irr

base_npv_10, base_irr = npv_irr_from_fcf(base_df, assumptions["WACC"])
base_npv_15, base_irr_15 = npv_irr_from_fcf(base_df, assumptions["Leadership_threshold"])

# Prepare sensitivity scenarios
sensitivity_results = []
# Price sensitivity: $68, $70, $72
for p in [68.0, 70.0, 72.0]:
    dfp = build_schedule(include_cannibal=False, include_building_rent=False, include_GA=True, price=p)
    npv10, irr = npv_irr_from_fcf(dfp, assumptions["WACC"])
    sensitivity_results.append({"Scenario":f"Price ${p}", "NPV@10%":npv10, "IRR":irr})

# Volume sensitivity: +/-15%
vol_base = assumptions["Volumes"].copy()
for factor,label in [(1.15,"Vol +15%"),(0.85,"Vol -15%")]:
    assumptions["Volumes"] = [int(round(v*factor)) for v in vol_base]
    dfv = build_schedule(include_cannibal=False, include_building_rent=False, include_GA=True, price=assumptions["Launch_price_base"])
    npv10, irr = npv_irr_from_fcf(dfv, assumptions["WACC"])
    sensitivity_results.append({"Scenario":label, "NPV@10%":npv10, "IRR":irr})
# restore volumes
assumptions["Volumes"] = vol_base

# Component cost +/-10%
orig_comp = assumptions["Component_cost_y1"]
for factor,label in [(1.10,"Comp +10%"),(0.90,"Comp -10%")]:
    assumptions["Component_cost_y1"] = orig_comp*factor
    dfc = build_schedule(include_cannibal=False, include_building_rent=False, include_GA=True, price=assumptions["Launch_price_base"])
    npv10, irr = npv_irr_from_fcf(dfc, assumptions["WACC"])
    sensitivity_results.append({"Scenario":label, "NPV@10%":npv10, "IRR":irr})
# restore comp
assumptions["Component_cost_y1"] = orig_comp

# Cannibalization scenario
df_can = case_cannibal
npv_can, irr_can = npv_irr_from_fcf(df_can, assumptions["WACC"])
sensitivity_results.append({"Scenario":"Include Cannibalization", "NPV@10%":npv_can, "IRR":irr_can})

# Building rent scenario
df_rent = case_building_rent
npv_rent, irr_rent = npv_irr_from_fcf(df_rent, assumptions["WACC"])
sensitivity_results.append({"Scenario":"Include Building Rent Opportunity Cost", "NPV@10%":npv_rent, "IRR":irr_rent})

# G&A excluded scenario
df_noGA = case_noGA
npv_noGA, irr_noGA = npv_irr_from_fcf(df_noGA, assumptions["WACC"])
sensitivity_results.append({"Scenario":"Exclude G&A (2%)", "NPV@10%":npv_noGA, "IRR":irr_noGA})

# Prepare summary tables for presentation
summary_metrics = {
    "Case":["Base (no cannibal, no rent, G&A included)","Include Cannibalization","Include Building Rent","Exclude G&A"],
    "NPV@10%":[base_npv_10,npv_can,npv_rent,npv_noGA],
    "IRR":[base_irr,irr_can,irr_rent,irr_noGA],
    "NPV@15%":[base_npv_15, npv_irr_from_fcf(case_cannibal,assumptions["Leadership_threshold"])[0], npv_irr_from_fcf(case_building_rent,assumptions["Leadership_threshold"])[0], npv_irr_from_fcf(case_noGA,assumptions["Leadership_threshold"])[0]]
}

sensitivity_df = pd.DataFrame(sensitivity_results)
summary_df = pd.DataFrame(summary_metrics)

# Display results
# Present the explicit assumptions table
assump_df = pd.DataFrame.from_dict(assumptions, orient='index', columns=["Value"])
print("\nModel Assumptions (explicit, used in calculations)")
print(assump_df.to_string())

print("\nBase Case Free Cash Flows (Years 0-5)")
print(base_df[["Units","Price","Revenue","Total_OpCosts","Depreciation","EBIT","Tax","OCF","FCF"]].to_string())

# Detailed table breaking down total operating costs (components shown separately: components, utilities, delivery, labour, S&M, G&A)
detailed_opcosts = base_df[[
    "Units","Price","Revenue","Total_components","Total_utilities","Total_delivery","Labor_cost","S_and_M","G_and_A","Total_OpCosts"
]].copy()

detailed_opcosts.columns = [
    "Volume","Price","Total_Revenue","Components","Utilities","Delivery","Labor","S_and_M","G_and_A","Total_OpCosts"
]

# per-unit variable cost excluding labour (handle division by zero for year 0)
detailed_opcosts["Var_Cost_per_unit"] = np.where(
    detailed_opcosts["Volume"]>0,
    (detailed_opcosts["Components"] + detailed_opcosts["Utilities"] + detailed_opcosts["Delivery"]) / detailed_opcosts["Volume"],
    0.0
)

# cannibalization amounts for the base case (base case excludes cannibalization -> zeros)
cann_base = [0.0] * (n_years + 1)
detailed_opcosts["Cannibalization"] = cann_base

print("\nDetailed Operating Cost Breakdown (Base Case)")
print(detailed_opcosts[[
    "Volume","Price","Total_Revenue","Components","Utilities","Delivery","Var_Cost_per_unit",
    "Labor","S_and_M","G_and_A","Cannibalization","Total_OpCosts"
]].to_string(index=True))

# Also show same detailed table for the 'Include Cannibalization' case for comparison
detailed_opcosts_can = case_cannibal[[
    "Units","Price","Revenue","Total_components","Total_utilities","Total_delivery","Labor_cost","S_and_M","G_and_A","Total_OpCosts"
]].copy()

detailed_opcosts_can.columns = [
    "Volume","Price","Total_Revenue","Components","Utilities","Delivery","Labor","S_and_M","G_and_A","Total_OpCosts"
]
detailed_opcosts_can["Var_Cost_per_unit"] = np.where(
    detailed_opcosts_can["Volume"]>0,
    (detailed_opcosts_can["Components"] + detailed_opcosts_can["Utilities"] + detailed_opcosts_can["Delivery"]) / detailed_opcosts_can["Volume"],
    0.0
)
# cannibalization values come from assumptions list (prepend year 0 = 0)
cann_list = [0.0] + assumptions["Cannibalization_losses"]
detailed_opcosts_can["Cannibalization"] = cann_list

print("\nDetailed Operating Cost Breakdown (Include Cannibalization)")
print(detailed_opcosts_can[[
    "Volume","Price","Total_Revenue","Components","Utilities","Delivery","Var_Cost_per_unit",
    "Labor","S_and_M","G_and_A","Cannibalization","Total_OpCosts"
]].to_string(index=True))

print("\nComparison Cases: Cannibalization / Building Rent / No G&A (FCF and Metrics)")
comparison_df = pd.concat([
    case_cannibal[["FCF"]].rename(columns={"FCF":"FCF_cannibal"}),
    case_building_rent[["FCF"]].rename(columns={"FCF":"FCF_rent"}),
    case_noGA[["FCF"]].rename(columns={"FCF":"FCF_noGA"})
], axis=1)
print(comparison_df.to_string())

print("\nSummary Metrics (NPV, IRR) for Key Cases")
print(summary_df.to_string(index=False))

print("\nSensitivity Analysis (selected scenarios)")
print(sensitivity_df.to_string(index=False))


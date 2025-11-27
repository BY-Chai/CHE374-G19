#%%
import pandas as pd
import numpy as np
import numpy_financial as npf
import matplotlib.pyplot as plt

# --- Project Assumptions ---
# All values derived from the BioScan Case PDF
inputs = {
    # Capital & Financials
    "capex": 24_000_000, 
    "salvage": 4_000_000, 
    "life": 5,
    "tax_rate": 0.25, 
    "wacc": 0.10, 
    "hurdle_rate": 0.15,
    
    # Revenue & Volume
    "price": 70.0, 
    "price_growth": 0.04,
    "volumes": [50_000, 250_000, 190_000, 80_000, 25_000],
    
    # Variable Costs (Year 1 Base)
    "comp_cost": 4.25, "comp_growth": 0.02,
    "util_cost": 0.45, "util_growth": 0.01,
    "deliv_cost": 1.90, "deliv_growth": 0.02,
    "labor_rate": 32.0, "labor_growth": 0.04,
    
    # Labor thresholds
    "workers_min": 6, 
    "workers_max": 8, 
    "vol_threshold": 100_000,
    
    # Fixed Costs & Risks
    "marketing": [100_000, 180_000, 40_000, 40_000, 0],
    "cannibal_sales": [800_000, 400_000, 200_000, 0, 0],
    "margin_loss_pct": 0.08, 
    "rent_opportunity": 125_000
}

# --- Cash Flow Engine ---
def run_model(scenario="Base Case", overrides=None):
    # Load data with potential overrides for sensitivity
    data = inputs.copy()
    if overrides:
        data.update(overrides)

    # Initialize variables for loop
    p, c = data['price'], data['comp_cost']
    u, d = data['util_cost'], data['deliv_cost']
    l = data['labor_rate']
    
    # Setup DataFrame
    cols = ['Revenue', 'Var Costs', 'Fixed Costs', 'Depreciation', 
            'Cannibalization', 'Rent Opp.', 'EBIT', 'Tax', 'OCF', 'FCF']
    df = pd.DataFrame(index=range(6), columns=cols).fillna(0.0)
    
    # Initial Investment
    df.loc[0, 'FCF'] = -data['capex']
    
    # Straight Line Depreciation
    annual_dep = (data['capex'] - data['salvage']) / data['life']

    for t in range(1, 6):
        i = t - 1
        vol = data['volumes'][i]
        
        # Revenue
        revenue = vol * p
        
        # Variable Costs (Step function for labor)
        workers = data['workers_min'] if vol < data['vol_threshold'] else data['workers_max']
        labor_total = workers * 2080 * l
        var_costs = (vol * (c + u + d)) + labor_total
        
        # Fixed Costs
        fixed = data['marketing'][i]
        
        # Risk Scenarios
        cannibal_loss = 0.0
        if scenario in ['Cannibalization', 'Combined Risks']:
            cannibal_loss = data['cannibal_sales'][i] * data['margin_loss_pct']
            
        rent_loss = 0.0
        if scenario in ['Rent Cost', 'Combined Risks']:
            rent_loss = data['rent_opportunity']
            
        # Income Statement Calculation
        ebit = revenue - var_costs - fixed - annual_dep - cannibal_loss - rent_loss
        tax = ebit * data['tax_rate']
        ocf = ebit - tax + annual_dep
        
        # Terminal Value
        salvage_val = data['salvage'] if t == 5 else 0.0
        
        # Update Table
        df.loc[t] = [revenue, var_costs, fixed, annual_dep, cannibal_loss, rent_loss, 
                     ebit, tax, ocf, ocf + salvage_val]
        
        # Apply Inflation
        p *= (1 + data['price_growth'])
        c *= (1 + data['comp_growth'])
        u *= (1 + data['util_growth'])
        d *= (1 + data['deliv_growth'])
        l *= (1 + data['labor_growth'])
        
    return df

# --- Analysis Execution ---
pd.options.display.float_format = '{:,.0f}'.format

# 1. Scenario Analysis
scenarios = {
    "Base Case": run_model("Base Case"),
    "Cannibalization": run_model("Cannibalization"),
    "Rent Cost": run_model("Rent Cost"),
    "Combined Risks": run_model("Combined Risks")
}

print("--- Base Case Cash Flow Schedule (Years 0-5) ---")
display_cols = ['Revenue', 'Var Costs', 'Fixed Costs', 'EBIT', 'Tax', 'OCF', 'FCF']
print(scenarios["Base Case"][display_cols])

print("\n--- NPV & IRR Comparison ---")
results = []
for name, df in scenarios.items():
    fcf = df['FCF']
    npv_10 = npf.npv(inputs['wacc'], fcf)
    npv_15 = npf.npv(inputs['hurdle_rate'], fcf)
    irr = npf.irr(fcf)
    results.append([name, npv_10, npv_15, irr])

res_df = pd.DataFrame(results, columns=["Scenario", "NPV @ 10%", "NPV @ 15%", "IRR"])
print(res_df.to_string(index=False, float_format=lambda x: "{:,.0f}".format(x) if x > 100 else "{:.2%}".format(x)))

# 2. Sensitivity Analysis (Spider Plot)
print("\n--- Sensitivity Analysis (Spider Plot Data) ---")

# Added Price Growth and Rent Cost to the drivers list
drivers = {
    'price': 'Sales Price',
    'volumes': 'Sales Volume',
    'price_growth': 'Price Growth Rate', # New addition
    'labor_rate': 'Labor Rate',
    'capex': 'Initial Investment',
    'wacc': 'Discount Rate (WACC)',
    'rent_opportunity': 'Rent Opp. Cost' # New addition
}

# Generate points from -20% to +20%
variations = np.linspace(0.80, 1.20, 21)
x_axis = (variations - 1) * 100
plot_data = {label: [] for label in drivers.values()}

base_npv = res_df.loc[0, "NPV @ 10%"]

for key, label in drivers.items():
    for mult in variations:
        overrides = {}
        
        # Handle special list/scenario logic
        if key == 'volumes':
            overrides[key] = [v * mult for v in inputs['volumes']]
        elif key == 'rent_opportunity':
            # For rent, we need to activate the scenario logic implicitly or just test pure cost change
            # However, since Rent is usually 0 in Base Case, variations on 0 are 0.
            # To test Rent sensitivity properly, we must assume Rent is ON, then vary the cost.
            # We will use the "Rent Cost" scenario baseline for this specific variable.
            pass 
        elif key != 'wacc':
            overrides[key] = inputs[key] * mult
            
        # Determine which scenario to run
        if key == 'rent_opportunity':
             # Special Case: Test sensitivity of Rent Amount ASSUMING Rent exists
             overrides['rent_opportunity'] = inputs['rent_opportunity'] * mult
             model = run_model("Rent Cost", overrides)
        else:
             model = run_model("Base Case", overrides)
        
        # Handle WACC sensitivity separately
        rate = inputs['wacc'] * mult if key == 'wacc' else inputs['wacc']
        val = npf.npv(rate, model['FCF'])
        
        plot_data[label].append(val)

# Summary Table (-20%, Base, +20%)
print(f"{'Variable':<20} {'-20%':>12} {'Base':>12} {'+20%':>12}")
print("-" * 60)
for label, values in plot_data.items():
    low, mid, high = values[0], values[10], values[20]
    print(f"{label:<20} ${low/1e6:>11.2f}M ${mid/1e6:>11.2f}M ${high/1e6:>11.2f}M")

# Plotting
try:
    plt.figure(figsize=(10, 6))
    markers = ['o', 's', '^', 'D', 'v', 'x', '+']
    
    for (label, values), mark in zip(plot_data.items(), markers):
        plt.plot(x_axis, values, label=label, marker=mark, markersize=4, linewidth=1.5)
    
    plt.axhline(base_npv, color='black', linestyle='--', alpha=0.3, linewidth=1)
    plt.axvline(0, color='black', linestyle='--', alpha=0.3, linewidth=1)
    
    plt.title("Sensitivity Analysis: Impact on NPV", fontsize=14)
    plt.xlabel("% Change in Input Variable", fontsize=11)
    plt.ylabel("NPV ($)", fontsize=11)
    plt.legend()
    plt.grid(True, alpha=0.2)
    plt.tight_layout()
    
    print("\n[Spider plot generated successfully]")
except Exception as e:
    print(f"Plotting error: {e}")
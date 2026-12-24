# Just-in-Time Dispatching in Beşiktaş

ISL467E term project. It forecasts restaurant preparation time and uses the forecast to decide when a courier should leave.

## Start the app

```
pip install -r requirements.txt
streamlit run app.py
```

On a Mac, XGBoost may ask for OpenMP. In that case run `brew install libomp` or `conda install llvm-openmp`.

## Files

| File | Content |
|---|---|
| `ISL467E_Report.pdf`, `ISL467E_Presentation.pdf` | Report and slides (editable `.docx` and `.pptx` included, slides have speaker notes) |
| `1_EDA_and_Preprocessing.ipynb` | Data analysis, creates `processed_delivery_data.csv` |
| `2_ML_PrepTime_Forecasting.ipynb` | Model comparison, creates `best_prep_time_model.joblib` and `model_metadata.json` |
| `3_Istanbul_VRP_Simulation.ipynb` | Simulation, creates `sim_*.csv` and `simulation_order_pool.csv` |
| `4_Capacity_and_Payroll_Experiments.ipynb` | High load, payroll and batching experiments, creates `figures/exp_v2/` (runs about 5 to 10 minutes) |
| `batch_sim.py` | Extended engine for trips with up to three orders |
| `besiktas_network.py`, `dispatch_sim.py`, `plot_style.py` | Code shared by the notebooks and the app |
| `app.py` | Streamlit app |
| `test_project.py`, `test_batch_sim.py` | Checks: `python -m pytest -q` (needs `pip install pytest`) |
| `besiktas_boundary.geojson`, `besiktas_nodes.csv`, `osrm_*` | Cached map data, so no download is needed |
| `figures/` | Figures and result tables used in the report |

Run the notebooks in the order 1, 2, 3, 4. All random numbers use fixed seeds.

## Sources

Data: Razan Ihab, *Food Delivery Orders & ETA Logistics Dataset*, Kaggle, CC BY 4.0. Map: © OpenStreetMap contributors. Distances: OSRM. Background map: CARTO.
# Python-Term-Project---JIT-D-spatch
# Python-Term-Project---JIT-D-spatch

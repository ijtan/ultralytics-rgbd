import wandb
import numpy as np

from collections import defaultdict
from tqdm import tqdm

ENTITY = "ijtan"


# PROJECTS = ['YOLOv7', 'YOLOv7-AC']
# METRICS = ['metrics/mAP_0.5', 'metrics/mAP_0.5:0.95']

PROJECTS = ["YOLOv8"]
METRICS = ["metrics/mAP50(B)", "metrics/mAP50-95(B)"]


state = "finished"
withinLastDays = 60


api = wandb.Api()

runs = []

from datetime import datetime, timedelta

for PROJECT in PROJECTS:
    gteDate = datetime.now() - timedelta(days=withinLastDays)
    proj_runs = api.runs(
        f"{ENTITY}/{PROJECT}", filters={"createdAt": {"$gte": gteDate.isoformat()}}
    )

    state_runs = [run for run in proj_runs if run.state == state]
    state_runs = proj_runs

    print(f"Found {len(proj_runs)} runs for project {PROJECT}")
    print(f"Only {len(state_runs)} runs are {state}")
    runs.extend(state_runs)


for run in tqdm(state_runs):
    for METRIC_NAME in METRICS:
        # values = run.history()[METRIC_NAME].values

        if f"{METRIC_NAME}_max" in run.summary:
            print(f"Skipping {METRIC_NAME} for {run.name} because it already exists")
            continue

        history = run.history()

        if METRIC_NAME not in history:
            print(f"Skipping {METRIC_NAME} for {run.name}")
            continue

        values = history[METRIC_NAME].values

        if np.isnan(values).all():
            print(f"Skipping {METRIC_NAME} for {run.name} as it is all NaN")
            continue

        values = values[~np.isnan(values)]
        run.summary[f"{METRIC_NAME}_max"] = np.max(values)
        # run.summary[f"{METRIC_NAME}_min"] = np.min(values)
        # run.summary[f"{METRIC_NAME}_std"] = np.std(values)

    run.summary.update()

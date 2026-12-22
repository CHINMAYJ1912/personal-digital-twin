import pandas as pd
import os


def save_habit_entry(data):

    file_name = "habit_log.csv"

    new_data = pd.DataFrame([data])

    if os.path.exists(file_name):

        old_data = pd.read_csv(file_name)

        if data["date"] in old_data["date"].astype(str).values:
            return False

        updated_data = pd.concat(
            [old_data, new_data],
            ignore_index=True
        )

    else:
        updated_data = new_data

    updated_data.to_csv(
        file_name,
        index=False
    )

    return True
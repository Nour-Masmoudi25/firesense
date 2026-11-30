"""Variables communes à l'entraînement et à l'agent AWS."""

FEATURES = ["tmax", "rh_min", "wind_max", "precip", "soil", "et0",
            "dry_days", "rain_7d", "rain_30d", "tmax_mean3", "rh_min_mean3",
            "tmax_lag1", "rh_min_lag1", "month", "doy", "lat", "lon",
            "tmax_anom", "rh_min_anom", "soil_anom", "zone_rate"]
FIRE_FEATURES = ["fire_1d", "fire_3d", "fire_7d", "nbr_fire_1d", "nbr_fire_7d"]

import pandas as pd
import numpy as np
import joblib
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

FEATURES = ["dow","month","dayofyear","lag_1","lag_7","lag_14","rolling_7","rolling_28","price"]

def make_features(df):
    parts=[]
    for (product,store), g in df.sort_values("date").groupby(["product_id","store_id"]):
        g=g.copy()
        g["dow"]=g.date.dt.dayofweek
        g["month"]=g.date.dt.month
        g["dayofyear"]=g.date.dt.dayofyear
        g["lag_1"]=g.units_sold.shift(1)
        g["lag_7"]=g.units_sold.shift(7)
        g["lag_14"]=g.units_sold.shift(14)
        g["rolling_7"]=g.units_sold.shift(1).rolling(7).mean()
        g["rolling_28"]=g.units_sold.shift(1).rolling(28).mean()
        parts.append(g)
    return pd.concat(parts).dropna(subset=FEATURES)

def train_demand(df, model_path):
    feat=make_features(df)
    # chronological holdout: last 20% of unique dates
    cut=feat.date.quantile(.8)
    train=feat[feat.date<=cut]; test=feat[feat.date>cut]
    model=LGBMRegressor(n_estimators=350, learning_rate=.04, num_leaves=20,
                        subsample=.85, colsample_bytree=.85, random_state=42, verbosity=-1)
    model.fit(train[FEATURES], train.units_sold)
    pred=np.maximum(0,model.predict(test[FEATURES]))
    mae=mean_absolute_error(test.units_sold,pred)
    rmse=float(np.sqrt(mean_squared_error(test.units_sold,pred)))
    wape=float(np.abs(test.units_sold-pred).sum()/max(np.abs(test.units_sold).sum(),1e-9))
    joblib.dump(model,model_path)
    return {"MAE":float(mae),"RMSE":rmse,"WAPE":wape,"test_rows":int(len(test)),
            "train_rows":int(len(train))}

def forecast_next_days(df, model, days=7):
    # Recursive forecast per product/store; lags and rolling means use prior observations/predictions.
    output=[]
    for (product,store), g in df.sort_values("date").groupby(["product_id","store_id"]):
        hist=list(g.units_sold.astype(float).tail(35))
        if len(hist)<14: continue
        last_date=g.date.max()
        price=float(g.price.dropna().tail(28).median())
        for step in range(1,days+1):
            dt=last_date+pd.Timedelta(days=step)
            row=pd.DataFrame([{
                "dow":dt.dayofweek,"month":dt.month,"dayofyear":dt.dayofyear,
                "lag_1":hist[-1],"lag_7":hist[-7],"lag_14":hist[-14],
                "rolling_7":np.mean(hist[-7:]),"rolling_28":np.mean(hist[-28:]),"price":price
            }])
            y=max(0,float(model.predict(row[FEATURES])[0]))
            output.append([dt,product,store,round(y,2)])
            hist.append(y)
    return pd.DataFrame(output,columns=["date","product_id","store_id","forecast_units"])

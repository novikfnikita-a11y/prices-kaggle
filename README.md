## И второй тоже

## Результаты

Средний Public LB по 5 сабмитам: **0.13557**.

Лучший прогон — **Ridge** на `feature_set=best`: CV RMSE 0.1326, Public LB **0.12550**. Воспроизводится через `uv run main.py model=ridge feature_set=best`.

Установка: поставить зависимости и положить файлы соревнования в data/raw/train.csv и data/raw/test.csv 

uv sync

По умолчанию обучение идёт БЕЗ логирования в MLflow (в conf/config.yaml стоит mlflow.enabled: false) 

обучение с дефолтными параметрами = ridge, feature_set baseline, импутация none, препроцессинг onehot, KFold на 5 фолдов. сохраняется ансамбль из моделей фолдов



uv run main.py
uv run main.py model=rf feature_set=best
uv run main.py feature_set.use=[base,area,garage]
uv run main.py imputation=none

С флагом save_submission=true main.py сохраняет сабмит в data/submissions/<Model>_<feature_set>_<config_hash>.csv (работает без MLflow):

uv run main.py model=ridge feature_set=best save_submission=true

вариации:

uv run main.py mlflow.enabled=false
uv run main.py cv.ensemble=false
uv run main.py 'cv.splitter._target_=sklearn.model_selection.ShuffleSplit'
uv run main.py model=lgbm preprocessing=native

mlflow.enabled=false обучает без логирования в mlflow

cv.ensemble=false обучить 1 модель на всех фолдах . true - сохранить все модели и усреднять предсказания


через cv.splitter можно указать какой сплитер нужен как _target_.

preprocessing=native передаёт категориальные колонки как dtype category (LightGBM; CatBoost и так всегда native). Для моделей, не умеющих category (ridge, rf, gbm, mlp), native запрещён — будет ошибка.

частотный признак NeighborhoodFreq принадлежит группе frequency: выбор feature_set=best сам включает FrequencyEncoder, отдельного переключателя encoding нет. импутация по умолчанию none — LotFrontage не входит в признаки, обычные пропуски заполняет ColumnTransformer.

Ансамбли Voting/Stacking : 

uv run main.py ensemble=voting
uv run main.py ensemble=stacking

ensemble=voting|stacking собирает VotingRegressor/StackingRegressor (conf/ensemble/<name>.yaml) из базовых моделей, заданных словарём estimators (name -> spec). У каждой базовой модели СВОИ признаки и препроцессинг: estimator, feature_set (use/exclude/scale), imputer, native_categorical, cat_feature_arg — то есть каждая модель это отдельный pipeline (features -> ... -> prep -> clf). Дефолт ensemble=none = одиночная модель из model= на общем препроцессинге. Имя рана и тег model берутся из ensemble.name (Voting/Stacking).

гайдик как менять фичи/препроцессинг базовой модели (в conf/ensemble/*.yaml или через CLI по имени модели):

uv run main.py ensemble=voting 'ensemble.estimator.estimators.ridge.feature_set.use=[base,area]'
uv run main.py ensemble=voting 'ensemble.estimator.estimators.gbm.feature_set.scale=false'
uv run main.py ensemble=voting 'ensemble.estimator.estimators.rf.imputer=null'
uv run main.py ensemble=stacking 'ensemble.estimator.final_estimator={_target_:sklearn.linear_model.Ridge,alpha:0.001}'

Пример базовой модели в conf/ensemble/voting.yaml   :

estimators:
  ridge:
    estimator: {_target_: sklearn.linear_model.Ridge, alpha: 10.0}
    feature_set: {use: [base, area, temporal], exclude: [], scale: true}
    imputer: null
    native_categorical: false

нейросеть активация, оптимизатор, лосс и планировщик задаются в виде _target_  в кфг:

uv run main.py model=mlp feature_set=best
uv run main.py model=mlp model.estimator.hidden_sizes=[128,64,32] model.estimator.dropout=0.3 model.estimator.batchnorm=true
uv run main.py model=mlp 'model.estimator.activation={_target_:torch.nn.GELU}'
uv run main.py model=mlp 'model.estimator.optimizer={_target_:torch.optim.AdamW,lr:0.0003,weight_decay:0.0001}'
uv run main.py model=mlp 'model.estimator.scheduler={_target_:torch.optim.lr_scheduler.CosineAnnealingLR,T_max:100}'
uv run main.py model=mlp 'model.estimator.loss={_target_:torch.nn.L1Loss}' model.estimator.epochs=300

estimator это prices_kaggle.torch_models.TorchMLPRegressor, дефолты в conf/model/mlp.yaml. скалярные ручки: hidden_sizes = список размеров слоёв, dropout, batchnorm, epochs, batch_size, scheduler_interval (epoch|step), device. компоненты как _target_: activation (torch.nn.*), optimizer (torch.optim.*), loss (MSELoss|L1Loss|HuberLoss), scheduler 

ран идентифицируется по run_id. (имя дефолтное у рана это {model}_{feature_set}_{config_hash})

тюнинг это отдельный ран через tune.py . метод подбора задаётся в конфиге (tuning=grid|random) сетка лежит в conf/model/<name>.yaml в ключе search:

примеры запуска тюнинга   :

uv run tune.py model=rf
uv run tune.py model=rf tuning=random
uv run tune.py model=catboost

Сабмит из рана или модели в mlflow:

uv run python utilki/submit.py cli.run_id=<RUN_ID>
uv run python utilki/submit.py cli.model_uri=models:/house-prices-ridge/<version>
uv run python utilki/submit.py cli.run_id=<RUN_ID> cli.output_path=my_sub.csv

Сабмит можно получить и без MLflow — прямо при обучении, флагом save_submission=true (файл кладётся в data/submissions/):

uv run main.py model=ridge feature_set=best save_submission=true

После загрузки на Kaggle записать Public LB скор в ран:

uv run python utilki/record_lb.py cli.run_id=<RUN_ID> cli.score=0.12567

record_lb.py привязывает скор с кагла к логам рана в млфлоу: cli.run_id указывает ран, cli.score это скор на лидерборде. Пишет метрику lb_public и тег lb_source, источник задаётся через cli.source .

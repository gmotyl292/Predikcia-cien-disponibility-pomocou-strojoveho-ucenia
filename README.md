├── data/                  # Ignorované v .gitignore (ochrana citlivých dát)
├── output/                # Vygenerované tabuľky a grafy (výstupy skriptu generate_results.py)
├── models/                # Implementácia modelov
│   ├── lqr.py             # Kvantilová regresia s LASSO
│   ├── qrf.py             # Random Forest
│   ├── lgbm.py            # LightGBM
│   └── mlp.py             # Dopredná neurónová sieť (PyTorch)
├── config.py              # Konfiguračné parametre
├── data_loader.py         # Načítanie a predspracovanie dát
├── eda.py                 # Exploratívna analýza dát
├── metrics.py             # Metriky (Pinball loss, TOPSIS, Kupiecov test)
├── walk_forward.py        # Expanding window validácia
├── run_pipeline.py        # Hlavný orchester pre trénovanie a evaluáciu
├── generate_results.py    # Generovanie LaTeX kódu a grafov
├── requirements.txt       # Zoznam závislostí
└── README.md              # Hlavná dokumentácia

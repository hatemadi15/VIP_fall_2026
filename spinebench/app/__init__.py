"""SpineBench's demo app: upload a spine MRI and see a trained model's segmentation at once, named by level.

    python -m spinebench.app serve --model <model folder>     the page, on http://127.0.0.1:7860
    python -m spinebench.app serve --stub                     the same page with boxes, no model
    python -m spinebench.app predict --model <folder> <scan> --out <folder>
    python -m spinebench.app package <trained model folder> --out <model folder>

The model plugs in as one folder (spinebench.app.predictors): any nnU-Net v2 model, B's included. docs/demo_app.md
says how to make B's from a Kaggle training output, install the app's requirements (requirements.txt here) and run
it. Research prototype only: not for clinical use.
"""

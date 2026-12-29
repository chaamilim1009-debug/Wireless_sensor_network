WSN ENERGY CONSUMPTION PREDICTION — VS CODE DEMO

RUN:
1. Extract this ZIP file.
2. Open the extracted folder in Visual Studio Code.
3. Install the Live Server extension (recommended).
4. Right-click index.html and choose "Open with Live Server".
5. Change the predictor sliders, choose a sensor node and click "Predict energy use".
6. Use "Reset demo" to restore sample values.

FILES:
- index.html: dashboard structure
- style.css: styling and responsive layout
- script.js: example node data, illustrative estimator, chart and interactions

IMPORTANT:
This website uses illustrative sample values and a simple formula so that the interface works immediately in a classroom demo. It does NOT load the InSecTT dataset, train Linear Regression / Decision Tree / Random Forest / SVR, or produce real experimental results.

For your actual implementation, train your model in Python using your chosen dataset, then connect the trained model to this website through a Flask or FastAPI backend. Do not present the demo formula's outputs as trained machine-learning results.

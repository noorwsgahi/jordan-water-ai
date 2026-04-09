# Jordan Water AI Assistant

A full Streamlit prototype for a Jordan-focused AI water management competition project.

## What is included
- Weekly water shortage prediction
- Water loss index and leakage/illegal connection risk
- Fairness analysis between districts
- Complaint keyword analysis (Arabic + English rules)
- Maintenance priority ranking
- Tanker need estimation
- Weekly supply schedule recommendation
- Explainable AI notes
- Scenario simulator
- Specialized AI assistant
- Official Jordan facts and official district population data

## Official sources included
- UNICEF Jordan WASH page
- World Bank Jordan Water Sector Efficiency press release
- WAJ services portal
- Jordan Department of Statistics population workbook

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Notes
- The district population file is official.
- The operational water-network values in the built-in demo dataset are simulated for prototype/demo use.
- You can upload your own CSV later if you have real water utility data.

## Recommended demo flow for the competition
1. Start on the Overview tab.
2. Show the official Jordan facts cards.
3. Open the Map & Fairness tab to prove the Jordan-specific problem.
4. Open AI Predictions to show explainable decisions.
5. Use Simulator to prove the model reacts to change.
6. End with AI Assistant and one-click action plan.

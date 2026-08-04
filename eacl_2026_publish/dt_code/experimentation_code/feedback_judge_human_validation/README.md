# Human validation of the feedback judges

This React/Vite app collects two independent human ratings of the updated B0,
B1, and verifier feedback. It uses the same 0--2 rubrics as the LLM quality
and diagnostic judges.

## Study design

- Training: 18 actual feedback items (6 per pipeline), with judge reference
  scores and evidence visible.
- Calibration: 24 actual items (8 per pipeline). Reference scores can be
  revealed, but revealed items are flagged and excluded from calibration IRR.
- Main: 75 blinded items (25 per pipeline). Pipeline identity, upstream label,
  and judge scores are hidden. The verifier gold diagnosis remains visible
  because it is required to score diagnostic correctness.
- The deterministic sample is stratified over pipeline, gold class, whether
  the upstream label matched gold, and the four-dimensional judge-score
  signature. Phases are disjoint and item order is interleaved.

The app records no confidence rating or notes. Each evaluator chooses their
own ID. Progress is stored in that browser's local storage, with one reset
allowed. Downloaded exports are separate and never overwrite judge outputs.

## Start the app

```bash
cd dt_code/experimentation_code/feedback_judge_human_validation
python3 prepare_study.py
npm install
npm run dev
```

Open the URL printed by Vite, normally `http://127.0.0.1:5173`. Each evaluator
runs the app locally, uses a different ID, completes all phases independently,
and clicks **Download progress**.

## Analyze two exports

```bash
python3 analyze_annotations.py person1_feedback_annotations.json person2_feedback_annotations.json --phase calibration
python3 analyze_annotations.py person1_feedback_annotations.json person2_feedback_annotations.json --phase main
```

The analysis reports exact agreement, unweighted Cohen's kappa, quadratic
weighted kappa, and mean absolute score difference for every dimension. It
also reports each human's agreement with the relevant LLM judge overall and
by pipeline, and writes a CSV for human disagreements.

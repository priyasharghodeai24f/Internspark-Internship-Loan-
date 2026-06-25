# Internspark-Internship-Loan-

Loan Approval Data Dive: Insights & Action Plan
The Process
•Forced all dirty data into clean formatting, scrubbed out the messy hidden spaces,
and coerced the categorical text into strict boolean (1/0) logic.

•Dropped the useless ID columns to ensure the models didn't "memorize" applicants.

•Hit the data with a Robust Scaler to make sure crazy financial outliers (like billionaires
or massive debts) didn't break our math.

•Pitched a fast distance-based algorithm (KNN) against a heavy-duty boundary finder
(SVC).

What the Data is Telling Us
•The "Safe Bet" Trap: The data is heavily skewed toward approved loans. 
It is
incredibly easy for a basic algorithm to just scream "Approve!" for everyone. We had
to force the math to look closely at the minority (rejections).

•The Margins Matter: The Support Vector Classifier (SVC) struggled unless we
perfectly balanced the class weights. Finding the exact boundary between a "good"
and "bad" borrower is highly complex.

•Outliers are Noise: Income and loan amounts are all over the place. Using median-
based scaling saved our algorithms from being entirely derailed by a few mega-loans.

Action Items for Alfido Tech
•The One-Click Pre-Approval: Use the high-confidence predictions to build a
"Check Your Rate in 60 Seconds" UI feature on the homepage without triggering a
hard credit pull.

•Gamified Credit Building: For users the model rejects, show them an interactive
dashboard: "If you lower your existing debt by X amount, your approval odds jump to
85%."

•The Failsafe Threshold: The model is good, but not perfect. We need to hard-
code a business rule: Any loan over ₹10,00,000 automatically bypasses the algorithm
and goes to a human manager.

•Target the 'Thin-File' Users: Traditional banks reject people with short credit
histories. We can use our scaled algorithmic boundaries to safely approve younger
demographics that big banks ignore.

•Automated Alert System: If the model's baseline approval rate suddenly jumps
from 70% to 90% in a single week, trigger an immediate Slack alert to the dev team
to pause the pipeline and check for a data breach.

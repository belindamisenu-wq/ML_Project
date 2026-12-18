from pathlib import Path
import csv
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "Mobile_Network_Signal_Strength_Project_Report.docx"
BLUE = "17365D"
LIGHT = "D9EAF7"
GRAY = "F2F4F7"

doc = Document()
sec = doc.sections[0]
sec.top_margin = Inches(.72); sec.bottom_margin = Inches(.7)
sec.left_margin = Inches(.78); sec.right_margin = Inches(.78)

styles = doc.styles
styles['Normal'].font.name = 'Times New Roman'; styles['Normal'].font.size = Pt(10.5)
styles['Normal'].paragraph_format.space_after = Pt(5)
for sty, sz in [('Title', 22), ('Heading 1', 15), ('Heading 2', 12), ('Heading 3', 11)]:
    styles[sty].font.name = 'Times New Roman'; styles[sty].font.size = Pt(sz)
    styles[sty].font.color.rgb = RGBColor.from_string(BLUE)
styles['Heading 1'].paragraph_format.keep_with_next = True
styles['Heading 2'].paragraph_format.keep_with_next = True
# The built-in Title style in this Word installation can carry a decorative
# bottom border. Remove it from the style and title paragraph for a plain cover.
title_ppr = styles['Title']._element.get_or_add_pPr()
for border in title_ppr.findall(qn('w:pBdr')):
    title_ppr.remove(border)

header = sec.header.paragraphs[0]
header.text = 'BSc Electrical and Electronic Engineering Project Report'
header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
header.runs[0].font.name = 'Times New Roman'; header.runs[0].font.size = Pt(8); header.runs[0].font.color.rgb = RGBColor(100,100,100)
footer = sec.footer.paragraphs[0]
footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = footer.add_run('Page ')
fld = OxmlElement('w:fldSimple'); fld.set(qn('w:instr'), 'PAGE'); footer._p.append(fld)

def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr(); shd = OxmlElement('w:shd'); shd.set(qn('w:fill'), fill); tcPr.append(shd)
def set_cell(cell, text, bold=False, size=8.5):
    cell.text = ''
    p = cell.paragraphs[0]; p.paragraph_format.space_after = Pt(0); p.paragraph_format.space_before = Pt(0)
    run = p.add_run(str(text)); run.bold = bold; run.font.name='Times New Roman'; run.font.size=Pt(size)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
def table(headers, rows, widths=None, size=8.2):
    t = doc.add_table(rows=1, cols=len(headers)); t.alignment=WD_TABLE_ALIGNMENT.CENTER; t.style='Table Grid'
    for i,h in enumerate(headers): set_cell(t.rows[0].cells[i],h,True,size); shade(t.rows[0].cells[i], LIGHT)
    for row in rows:
        cells=t.add_row().cells
        for i,v in enumerate(row): set_cell(cells[i],v,False,size)
    if widths:
        for row in t.rows:
            for i,w in enumerate(widths): row.cells[i].width=Inches(w)
    doc.add_paragraph().paragraph_format.space_after=Pt(1)
    return t
def para(text='', style=None, boldlead=None, italic=False):
    p=doc.add_paragraph(style=style)
    if boldlead and text.startswith(boldlead):
        p.add_run(boldlead).bold=True; p.add_run(text[len(boldlead):])
    else:
        r=p.add_run(text); r.italic=italic
    return p
def heading(text, level=1): doc.add_heading(text, level=level)
def bullet(text): doc.add_paragraph(text, style='List Bullet')
def numbered(text): doc.add_paragraph(text, style='List Number')
def figure(rel, caption, width=6.15):
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    path=ROOT/rel
    if path.exists(): p.add_run().add_picture(str(path),width=Inches(width))
    else: p.add_run(f'[Figure file unavailable: {rel}]').italic=True
    cp=doc.add_paragraph(caption); cp.alignment=WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.space_after=Pt(7)
    for run in cp.runs: run.italic=True; run.font.size=Pt(9)
def pagebreak(): doc.add_page_break()

# Cover
p=doc.add_paragraph(style='Title'); p.alignment=WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before=Pt(76)
ppr = p._p.get_or_add_pPr()
for border in ppr.findall(qn('w:pBdr')):
    ppr.remove(border)
r=p.add_run('IMPLEMENTATION AND COMPARISON OF MACHINE LEARNING ALGORITHMS FOR PREDICTING MOBILE NETWORK SIGNAL STRENGTH')
r.bold=True; r.font.name='Times New Roman'; r.font.size=Pt(20); r.font.color.rgb=RGBColor(0,0,0)
para('A BSc Electrical and Electronic Engineering Project Report').alignment=WD_ALIGN_PARAGRAPH.CENTER
for _ in range(2): doc.add_paragraph()
for label in ['Student name: [To be completed]', 'Student ID: [To be completed]', 'Department: [To be completed]', 'Institution: [To be completed]', 'Project supervisor: [To be completed]', 'Academic year / submission date: [To be completed]']:
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.add_run(label)
para('Prepared from the dataset and executed project outputs available in the local project folder.').alignment=WD_ALIGN_PARAGRAPH.CENTER
pagebreak()

heading('Abstract',1)
para('This project implements and compares supervised regression methods for predicting the dataset field Level from contextual, location and network records in an urban multi-operator cellular dataset. The supplied CSV contains 30,925 observations and 51 fields. Level was selected as the target because it is complete and was used by the executed project code; however, the CSV does not define its measurement standard or unit, so results are reported in Level units and no unsupported claim is made that it is specifically RSRP or RSSI. Rows were divided by SessionID using one 80:20 grouped holdout, producing 23,201 training and 7,724 test observations from 18 and 5 sessions, respectively. Imputation, IQR-based clipping of numeric predictors, robust scaling and one-hot encoding were fit on training data only. Eight model versions were compared. The baseline Random Forest achieved the strongest held-out scores (MAE 6.2477, MSE 67.1942, RMSE 8.1972, R² 0.4250). Tuning did not improve its test score. Geographic coordinates were the strongest model-level predictors in permutation analysis. Residuals showed a tendency to overpredict numerically low Level values and underpredict high values, indicating regression toward the middle of the observed range. The result supports Random Forest as the best of the evaluated candidates on this split, but the moderate R², single grouped split, only five test sessions, uncertain target definition and possible spatial dependence limit claims of deployment readiness. Further validation across routes, time periods and sites is recommended.')
para('Keywords: cellular networks; signal strength; regression; Random Forest; grouped validation; feature importance; telecommunications.')

heading('1. Introduction and Background',1)
para('Reliable mobile coverage is an important part of cellular service quality. Received signal measurements vary with position, serving cell, radio technology, mobility and the physical environment. Operators therefore use coverage measurements to assess service, identify weak areas, plan infrastructure and prioritize field investigations. Empirical coverage measurements are costly to obtain everywhere, motivating data-driven approaches that estimate signal-related values from measured context.')
para('Machine learning regression can learn relationships between a measured response and several input variables without requiring every propagation mechanism to be specified explicitly. Prior work has used Random Forests with spatial and contextual variables to construct signal-strength maps, and other studies have compared supervised methods for mobile coverage prediction (Alimpertis et al., 2019; Ahmad Fauzi et al., 2022). Such studies provide motivation, but their results cannot be transferred directly to a different dataset, target definition or validation design.')
para('The present work uses a supplied urban multi-operator dataset. The data record contains spatial, mobility, operator, network and radio-related fields. The accompanying dataset description concerns collection in a dense urban area around Sunway University in Selangor, Malaysia, but the model analysis is constrained to the fields actually present in raw_dataset.csv. In particular, the file contains SNR and several level/quality fields but no column literally named RSRQ or SINR. Level is retained as the target label used in the code; its exact engineering definition requires confirmation from the dataset authors or measurement documentation.')

heading('2. Problem Statement',1)
para('Mobile network signal quality varies across locations and operating conditions. A practical challenge is to estimate a signal-strength-related observation from available contextual and network features while maintaining a fair estimate of generalization to unseen measurement sessions. This project frames the task as supervised regression: given an observation’s selected predictors, estimate its Level value. The study compares several standard algorithms and examines their errors and feature reliance.')
para('The central research problem is therefore: among the evaluated regression algorithms and under the project’s session-grouped holdout protocol, which model predicts Level most accurately, and what limitations affect confidence in that finding? The problem is not to establish a causal propagation law or a universal mobile coverage predictor.')

heading('3. Aim and Specific Objectives',1)
para('Aim: To implement and compare supervised machine learning regression algorithms for predicting mobile network signal strength using the supplied dataset.')
para('Specific objectives:')
for x in [
 'Inspect the dataset structure, data quality and target distribution.',
 'Prepare predictor fields using a preprocessing pipeline that avoids fitting transformations on the test data.',
 'Train and compare Linear Regression, Decision Tree, Random Forest, Support Vector Regression and K-Nearest Neighbours regression models.',
 'Tune selected tree and SVR models using grouped cross-validation within the training data.',
 'Evaluate held-out predictions using MAE, MSE, RMSE and R², and analyse residual patterns.',
 'Examine feature influence using correlation, permutation importance, tree importance and partial dependence.',
 'State limitations and propose further validation and data collection needed before operational use.'
]: numbered(x)

heading('4. Literature Review',1)
heading('4.1 Signal prediction and radio propagation',2)
para('Radio propagation is influenced by distance, frequency, antenna configuration, terrain, buildings, foliage and time-varying channel conditions. Empirical propagation models encode simplified relationships such as path loss with distance, while measurement-driven models estimate responses from observed examples. The latter can represent irregular local patterns, but they depend on data coverage and may not extrapolate reliably beyond sampled routes or sites. ITU-R P.1812 describes a terrain-profile-based path-specific method for point-to-area terrestrial services; it is useful as a standards-based propagation context, but was not implemented or benchmarked in this project.')
heading('4.2 Machine learning for cellular coverage',2)
para('Alimpertis et al. (2019) studied city-wide signal-strength mapping with Random Forests using spatial and contextual features. Their work is relevant because a tree ensemble can capture nonlinear interactions and spatially varying regions. Ahmad Fauzi et al. (2022) evaluated supervised algorithms for mobile network coverage prediction, supporting comparative model evaluation as an appropriate research design. Le et al. (2021) also explored regression and tree methods for RSSI prediction from coordinates. These studies illustrate the range of possible approaches; their targets, features, measurement conditions and split protocols differ from those in this project.')
heading('4.3 Candidate algorithms',2)
para('Linear Regression provides an interpretable additive linear baseline. A Decision Tree partitions feature space into regions and predicts a constant or average response within terminal regions, allowing nonlinear rules but often having high variance. Random Forest averages randomized trees to reduce variance and can model interactions among mixed features (Breiman, 2001). SVR estimates a function with a tolerance tube around the observations; in this project the compared SVR uses a linear kernel, so it is a linear-margin regression baseline (Cortes & Vapnik, 1995). KNN regression predicts from nearby training observations and can represent local patterns, but depends on feature scaling and the chosen neighbourhood.')
heading('4.4 Evaluation design and research gap',2)
para('A useful comparison requires consistent splits and preprocessing. Measurements from the same session can be dependent; grouping by SessionID reduces the risk that near-duplicate temporal observations from one session appear in both train and test sets. However, a single group holdout remains sensitive to which sessions were selected. The current experiment evaluates a realistic session separation within the supplied data, but additional route- or time-based tests are needed to establish broader transferability.')
para('The contribution of this project is an executed, reproducible comparison on the provided dataset with a session-grouped holdout, preprocessing fitted on the training portion and post hoc residual/feature analysis. It is a dataset-specific comparison rather than a novel propagation model.')

heading('5. Research Methodology',1)
para('The study followed a quantitative experimental workflow. First, the CSV was inspected and descriptive statistics and plots were generated. Second, exact duplicates were checked and predictor types were prepared. Third, SessionID-based partitioning produced a training set and an independent test set. Fourth, preprocessing was encapsulated in a pipeline. Candidate regressors were fit and evaluated on the same held-out records. Hyperparameter searches used only training records, with three-fold grouped cross-validation. Finally, residual diagnostics and feature explanations were calculated for the leading baseline model.')
table(['Stage','Method applied','Purpose'],[
 ['Data audit','Shape, missingness, duplicates, ranges, frequencies and plots','Establish data quality and understand available measurements'],
 ['Split','GroupShuffleSplit, 80:20, random_state 42, grouping by SessionID','Keep sessions intact across train/test'],
 ['Preprocess','Train-fitted median/mode imputation, numeric IQR capper, RobustScaler, one-hot encoding','Handle missingness, limit predictor extremes and support scale-sensitive estimators'],
 ['Model comparison','Five algorithms, common split and predictor pipeline','Compare under a common test set'],
 ['Tuning','GridSearchCV for Decision Tree; RandomizedSearchCV for Random Forest and linear SVR; 3 grouped folds','Select candidates without using test scores'],
 ['Interpretation','Pearson correlations, tree importance, test permutation importance, PDP and local perturbation','Describe association and fitted-model behavior']
], [1.1,3.15,2.55])
para('A limitation of the model comparison is that the train/test split contains only 23 sessions in total: 18 training sessions and 5 test sessions. Although the test set has 7,724 records, the independent grouping units are five sessions. Thus, record count should not be mistaken for five thousand independent environmental scenarios. No confidence intervals or repeated external validation were generated.')

heading('6. Dataset Description',1)
para('The project CSV contains 30,925 rows and 51 columns. The associated dataset documentation describes a multi-operator urban collection in Selangor, Malaysia, with 4G/5G and walking/driving contexts. The CSV itself lists two Mobility categories, Walking and Driving, and three Operatorname categories. It has no explicit RSRQ, SINR or frequency-band column. Although ARFCN is present, it has one observed value in this file; BANDWIDTH also has a single populated value of 20. This means those fields cannot explain variation in this particular sample as modeled.')
para('For the executed experiment, Level is the target and SessionID is used only as the grouping variable. Timestamp and contemporaneous radio/performance measurements were excluded from the operational predictor set. The data dictionary below describes each field conservatively from its name and observed format; where measurement semantics are not supplied in the CSV, the interpretation is explicitly tentative.')

cols = [
('Timestamp','str','Timestamp / measurement time; excluded from the fitted predictor set.'),
('Longitude','float','Geographic longitude of measurement; strong spatial predictor.'),
('Latitude','float','Geographic latitude of measurement; strongest spatial predictor.'),
('Speed','float','Reported movement speed; unit is undocumented.'),
('Operatorname','str','Operator label (three categories); operator context.'),
('Node','float','Serving node identifier; categorical code, not a continuous magnitude.'),
('CellID','float','Serving cell identifier; categorical code.'),
('LAC','float','Location-area code; constant in the observed file.'),
('NetworkTech','str','Reported technology category (4G or 5G).'),
('Level','float','Selected target; exact measurement definition and unit not stated.'),
('Qual','float','Quality-related radio field by name; exact definition undocumented; excluded.'),
('SNR','float','Signal-to-noise-ratio-labelled field; unit/definition not stated; excluded from operational model.'),
('CQI','float','Channel-quality-indicator-labelled field; definition not supplied; excluded.'),
('LTERSSI','float','LTE RSSI-labelled field; sparse and excluded to avoid contemporaneous leakage.'),
('ARFCN','float','Radio channel number; constant in observed data.'),
('DL_bitrate','float','Downlink bit-rate field; unit/measurement timing undocumented; excluded.'),
('UL_bitrate','float','Uplink bit-rate field; unit/measurement timing undocumented; excluded.'),
('PSC','float','Physical scrambling code-labelled identifier; treated as category.'),
('Altitude','float','Altitude field; unit/reference not stated.'),
('Accuracy','float','Position accuracy field by name; unit not stated.'),
('State','str','State/status code; three categories, meaning not defined in CSV.'),
('SERVINGTIME','float','Serving-time field by name; units/meaning not documented.'),
('BANDWIDTH','float','Bandwidth-labelled field; populated value is 20; unit not provided.'),
('SecondCell_NODE','float','Secondary-cell node identifier; categorical code.'),
('SecondCell_CELLID','float','Secondary-cell identifier; categorical code.'),
('SecondCell_RSRP','float','Secondary-cell RSRP-labelled measurement; exact measurement details not supplied; excluded.'),
('SecondCell_SNR','float','Secondary-cell SNR-labelled field; excluded.'),
('SecondCell_PSC','float','Secondary-cell code; treated as category.'),
('SecondCell_ARFCN','float','Secondary-cell channel number; constant where present.'),
('NTech1','str','Neighbour-cell technology label (4G/5G); semantic mapping not further documented.'),
('NCellid1','str','Neighbour-cell identifier; categorical.'),
('NLAC1','float','Neighbour-cell location-area code; categorical identifier.'),
('NCell1','float','Neighbour-cell code; categorical identifier.'),
('NARFCN1','float','Neighbour-cell channel number; categorical code, constant where populated.'),
('NRxLev1','float','Neighbour receive-level-labelled measurement; definition/unit not supplied; excluded.'),
('NQual1','float','Neighbour quality-labelled measurement; definition/unit not supplied; excluded.'),
('PINGAVG','float','Average ping result; nearly all missing and excluded.'),
('PINGMIN','float','Minimum ping result; nearly all missing and excluded.'),
('PINGMAX','float','Maximum ping result; nearly all missing and excluded.'),
('PINGSTDEV','float','Ping variability field; nearly all missing and excluded.'),
('PINGLOSS','float','Ping-loss field; nearly all missing and excluded.'),
('TESTDOWNLINK','float','Test downlink result; nearly all missing and excluded.'),
('TESTUPLINK','float','Test uplink result; nearly all missing and excluded.'),
('TESTDOWNLINKMAX','float','Maximum test downlink result; nearly all missing and excluded.'),
('TESTUPLINKMAX','float','Maximum test uplink result; nearly all missing and excluded.'),
('Test_Status','str','Test status label; not used as predictor.'),
('Mobility','str','Mobility category (Walking/Driving).'),
('Node_Longitude','float','Longitude associated with node/site by name; node coordinate.'),
('Node_Latitude','float','Latitude associated with node/site by name; node coordinate.'),
('SessionID','int','Session grouping identifier; used for splitting, not as predictor.'),
('ElapsedTime','float','Elapsed-time field; unit not documented; included in model inputs.')]
table(['Column','CSV dtype','Conservative interpretation / role'], cols, [1.45,.75,4.55], 7.1)
para('Predictor/target designation is purpose-specific. Level is the response. The baseline operational predictor fields include location, speed, operator, serving-cell/network identifiers and mobility/context fields retained by the executed preprocessing script. SessionID is a grouping key, not an input. Radio readings such as SNR, CQI, LTERSSI, Qual, SecondCell_RSRP, NRxLev1 and NQual1 were excluded because they are contemporaneous signal-related measurements that may reveal the target at prediction time. If the intended deployment has these measurements available before prediction, a separately defined radio-aware model could be studied, but it would answer a different, potentially leakage-prone question.')

heading('7. Data Preprocessing',1)
heading('7.1 Integrity checks',2)
para('There were no exact duplicate rows and no missing Level values. Text fields were whitespace-normalized. Numeric-looking object fields were converted when nearly all populated values parsed numerically. Cell, node, location-area, channel and related code fields were converted to categorical strings rather than treated as quantities. No negative Speed or Accuracy values were found. Since the CSV does not document units or valid physical ranges for these fields, the workflow did not silently delete observations based on guessed limits.')
heading('7.2 Missing values',2)
para('Missingness is concentrated in fields that were excluded from the baseline model. CQI has 6,302 missing values; LTERSSI has 21,032. Secondary-cell fields have 11,208 missing observations each, with NCellid1 missing 11,210 and several neighbour fields missing 6,429. Ping fields have 30,859 missing observations each; test throughput fields have roughly 30,856–30,857 missing values. For the predictors retained in a model, numeric missing values are imputed using the training-set median and categorical missing values using the training-set most frequent category. This preserves observations while avoiding imputation statistics computed from the test set.')
heading('7.3 Duplicate records and outliers',2)
para('Exact duplicate records were checked and none were found, so no rows were removed for duplication. The 1.5×IQR rule identified no Level values beyond the sample fences. This rule is only a flagging heuristic and does not prove that no unusual observations exist. Numeric predictor extremes are capped at training-set IQR limits inside the pipeline, rather than deleting rows. The target is not clipped or scaled, preserving its observed values and allowing error metrics to remain in Level units.')
heading('7.4 Encoding and scaling',2)
para('Categorical predictors are one-hot encoded with unseen test categories ignored safely. Numeric predictors are robust-scaled using training-set medians and interquartile ranges. Scaling is important for linear/SVR and KNN models because distances or coefficient optimization can be sensitive to feature magnitude; tree-based models generally do not require it, but use of the shared preprocessing pipeline supports a consistent comparison. The transformed feature matrix has 622 columns after encoding.')
heading('7.5 Leakage control',2)
para('The group split was created before fitting imputers, clipping bounds, scaling statistics or one-hot category vocabularies. Each transformation is fitted only on training observations and then applied to the test observations. Hyperparameter selection uses grouped folds only within the training partition; test data are not used for selection. The target is not input to the transformation pipeline. The target-adjacent radio indicators and downstream throughput/ping fields are excluded from the operational baseline. These choices reduce preprocessing and target leakage, though they do not eliminate spatial/temporal dependence within sessions or guarantee independence among nearby locations.')

heading('8. Exploratory Data Analysis',1)
heading('8.1 Target distribution',2)
para('Level spans −118.5 to −58.5, with mean −88.4637, median −88.0 and standard deviation 11.0621. The most frequent histogram interval is −90 to −81 (10,947 rows), followed by −100 to −91 (8,625 rows). The central concentration suggests the model receives many moderate-to-low numeric Level readings, with fewer observations near the range boundaries. Because the target unit is undocumented, this report does not label the range as dBm.')
figure('eda_outputs/01_level_distribution.png','Figure 1. Distribution of Level in the supplied observations. The horizontal values are reported as stored; the CSV does not define the unit.')
heading('8.2 Correlation and relationships',2)
para('Pairwise Pearson correlation with Level is strongest for LTERSSI (r = 0.9280, n = 9,893), SecondCell_RSRP (r = 0.6661, n = 19,717) and NRxLev1 (r = 0.6427, n = 24,496), followed by SNR (r = 0.3517, n = 30,925) and CQI (r = 0.2271, n = 24,623). These pairwise values use available cases and differ in sample size. The strongest values are not used by the operational model because these are same-time radio measurements that may be unavailable at the prediction point or leak a near-direct proxy of the target. Correlation is association and can also be affected by shared measurement construction.')
para('Coordinates show modest linear correlations individually (Longitude r≈0.096 and Node_Longitude r≈0.099), but low Pearson correlation does not rule out nonlinear spatial structure. Tree models can partition geographic regions and interactions that a linear correlation coefficient cannot summarize.')
figure('eda_outputs/04_correlation_heatmap.png','Figure 2. Correlation heatmap for numeric fields. Correlations are pairwise linear associations and do not establish causation.')
heading('8.3 Categories and unusual fields',2)
para('Level differs descriptively by technology: the 4G subset has mean −84.19 (n = 9,893) and the 5G subset mean −90.47 (n = 21,032). This is not a causal comparison of 4G and 5G because records may differ by location, operator, cell, route and measurement context. The LAC and ARFCN fields are constant; BANDWIDTH is populated with 20 where available; secondary ARFCN fields are also constant where present. Constant predictors provide no within-sample discrimination and are redundant for model learning. These observations should not be generalized beyond this data extract.')
para('The boxplot/outlier analysis did not identify Level observations outside the 1.5×IQR fences, although the model residual analysis later identifies individual large errors. Target outlier screening and model error analysis answer different questions: an observation may be valid but difficult to predict.')

heading('9. Implementation of Machine Learning Algorithms',1)
para('All models used the same held-out records and a shared train-fitted preprocessing pipeline. The implementations were executed locally using Python 3.13, pandas, NumPy, scikit-learn, Matplotlib and Seaborn. The code and intermediate tables remain in the project folder. Five regression algorithms were examined:')
table(['Algorithm','Principle','Suitability and caveat'],[
 ['Linear Regression','Fits a linear combination of transformed predictors by minimizing squared residuals.','Interpretable baseline; may miss nonlinear location/cell interactions.'],
 ['Decision Tree Regressor','Recursively partitions feature space and predicts within terminal leaves.','Captures nonlinear thresholds; a single tree can be unstable and overfit.'],
 ['Random Forest Regressor','Averages predictions from randomized trees.','Captures nonlinear interactions and can reduce single-tree variance; less directly interpretable.'],
 ['Support Vector Regression','Fits a function with an epsilon-insensitive loss; linear kernel used in this run.','Regularized comparison model; scaling is important; this is not a nonlinear-kernel SVR.'],
 ['K-Nearest Neighbours Regressor','Averages target values among nearby training points in feature space.','Can represent local patterns; performance depends on scaling, encoding and neighborhood geometry.']
], [1.35,2.8,2.6], 8)
para('The baseline comparison includes Linear Regression, Decision Tree, Random Forest, linear-kernel SVR and KNN. The tuning run separately evaluates a selected Decision Tree grid and randomized searches for Random Forest and linear SVR. Random Forest and SVR randomized searches sampled two candidates each to keep the run practical; thus those searches are exploratory rather than exhaustive. Three-fold grouped cross-validation was used for search. The saved search configuration and best parameters are in tuning_results/best_search_results.csv.')

heading('10. Model Evaluation and Comparison',1)
heading('10.1 Metrics',2)
para('Let yᵢ be the observed Level for record i, ŷᵢ its prediction, ȳ the mean observed target in the evaluation set and n the number of evaluated records. Lower MAE, MSE and RMSE indicate smaller errors; higher R² is better.')
for s in ['MAE = (1/n) Σᵢ₌₁ⁿ |yᵢ − ŷᵢ|', 'MSE = (1/n) Σᵢ₌₁ⁿ (yᵢ − ŷᵢ)²', 'RMSE = √MSE', 'R² = 1 − [Σᵢ₌₁ⁿ (yᵢ − ŷᵢ)²] / [Σᵢ₌₁ⁿ (yᵢ − ȳ)²]']:
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; r=p.add_run(s); r.bold=True; r.font.name='Cambria Math'; r.font.size=Pt(11)
para('MAE is the mean absolute error in target units and is relatively easy to interpret. MSE is in squared target units and penalizes large misses disproportionately. RMSE returns to target units and remains sensitive to large residuals. R² compares squared error to a mean-only reference; it may be negative when a model is worse than that reference. Since Level units are unknown, errors are not described as dB or dBm.')
heading('10.2 Held-out scores',2)
scores = [
('Random Forest','Baseline','6.2477','67.1942','8.1972','0.4250'),
('Random Forest','Tuned','6.3005','67.5402','8.2183','0.4220'),
('SVR (linear)','Baseline','7.2004','89.2383','9.4466','0.2363'),
('Linear Regression','Baseline','7.2667','90.1939','9.4970','0.2281'),
('SVR (linear)','Tuned','7.4239','92.3933','9.6121','0.2093'),
('Decision Tree','Tuned','7.3225','99.5310','9.9765','0.1482'),
('KNN','Baseline','7.8080','104.1794','10.2068','0.1084'),
('Decision Tree','Baseline','8.3566','130.5601','11.4263','−0.1173')]
table(['Model','Stage','MAE','MSE','RMSE','R²'],scores,[1.4,1,.85,.95,.9,.7],8.4)
figure('evaluation_results/metric_comparison.png','Figure 3. Test-set metric comparison across evaluated model versions. Metrics use different scales; lower error is better and higher R² is better.',6.0)
heading('10.3 Tuning comparison and overfitting evidence',2)
para('The tuned Decision Tree improved over its baseline on the held-out set: MAE decreased from 8.3566 to 7.3225, RMSE from 11.4263 to 9.9765, and R² increased from −0.1173 to 0.1482. Tuned Random Forest was slightly worse than baseline (RMSE 8.2183 versus 8.1972; R² 0.4220 versus 0.4250). Tuned linear SVR was also worse than baseline (RMSE 9.6121 versus 9.4466; R² 0.2093 versus 0.2363). Selecting the lowest cross-validation score does not guarantee improvement on a particular test set.')
para('The tuned Decision Tree’s best-CV training RMSE was 5.0552 and validation RMSE 9.9706, a 4.9154 gap. The tuned Random Forest gap was 4.1211 (4.1961 training versus 8.3172 validation). These gaps suggest overfitting within the search folds. The tuned SVR gap was 1.1924 (8.7826 versus 9.9750). The baseline Decision Tree’s negative test R² indicates poor generalization relative to the test mean; without a saved baseline training score, a train–test gap cannot be quantified for that version. Linear methods may underfit nonlinear relationships, but that cannot be concluded solely from a lower test score.')

heading('11. Results and Discussion',1)
heading('11.1 Prediction behavior',2)
para('The baseline Random Forest has test MAE 6.2477 and RMSE 8.1972 Level units. Its R² of 0.4250 indicates that, on this particular test split, it accounts for about 42.5% of the target variation relative to a test-set mean predictor. This is a useful improvement over the other evaluated candidates, but leaves substantial unexplained variation. The model should not be described as highly accurate without a defined application tolerance and stronger external validation.')
figure('best_model_analysis/actual_vs_predicted.png','Figure 4. Actual versus predicted Level for the baseline Random Forest. The 45-degree reference indicates exact predictions; scatter away from it represents error.',6.05)
figure('best_model_analysis/residual_vs_predicted.png','Figure 5. Residuals (prediction minus actual) against fitted predictions. A residual near zero is desirable; systematic patterns suggest bias or model misspecification.',6.0)
heading('11.2 Residual distribution and bias',2)
para('For the 7,724 held-out observations, mean residual (prediction minus actual) is +1.9392 and median residual is +2.4548. The model overpredicts numerically in 4,952 cases (64.1%) and underpredicts in 2,772 (35.9%). The mean absolute error is 6.2477; 90th and 95th percentile absolute errors are 12.6265 and 15.5253. There are 1,392 errors greater than 10 Level units (18.0% of the test set), and the maximum absolute error is 52.9654.')
para('The average residual changes across the target range: in the weakest numeric Level quintile (−118.5 to −98), mean residual is +7.65; in the strongest numeric quintile (−81 to −58.5), it is −6.89. This indicates shrinkage toward the middle: the model tends to predict less extreme values than observed. If the Level field is confirmed to be a conventional negative dBm-like strength measure, the weak-end positive residual means predicted values are less negative (strength overstated), while the strong-end negative residual means predictions are more negative (strength understated). Until the field is confirmed, the report describes this only in numeric Level direction.')
para('Twenty-four of the 25 largest errors have actual Level equal to the sample maximum of −58.5. This warrants checking the corresponding raw records, measurement boundary, cell/session context and possible sensor or logging saturation. It is not sufficient evidence that those observations are erroneous. The worst row (source row 9021) has actual −58.5 and prediction −111.465, residual −52.965. One-at-a-time perturbations of its latitude and longitude toward training medians change the model prediction by about +10.50 and +6.01 Level units, respectively; these are model sensitivity checks, not additive explanations or causal effects.')
heading('11.3 Feature analysis and engineering interpretation',2)
para('The baseline Random Forest’s test-set permutation importance shows the largest RMSE increase when Latitude is shuffled (+5.222), followed by Longitude (+2.277) and NetworkTech (+1.288). Other measured effects are much smaller: Node_Longitude +0.241, Operatorname +0.135, SERVINGTIME +0.125, Altitude +0.110 and ElapsedTime +0.069. The tree’s grouped impurity importance also ranks Latitude and Longitude highly. This indicates the fitted model relies heavily on spatial context and technology, not that changing latitude or technology causes a signal change.')
figure('explainability_results/permutation_importance.png','Figure 6. Holdout permutation importance for the baseline Random Forest. Importance is the rise in RMSE after shuffling a feature; correlated predictors can share or mask importance.',5.9)
para('Partial dependence curves for latitude and longitude are nonlinear and uneven, while speed and altitude appear flatter over their plotted ranges. PDP averages predictions while varying one feature and can create unrealistic combinations when features are correlated. Here, coordinates, cell identity and route context are structured, so PDP curves are exploratory descriptions of the model, not physical response laws. The model does not include a direct DistanceToNode_m predictor; thus the importance analysis cannot directly quantify distance influence. Environmental variables such as terrain, building clutter, antenna azimuth/height/power, indoor/outdoor state and vegetation are not represented explicitly. Coordinates may proxy some of these unmeasured factors.')
figure('explainability_results/partial_dependence.png','Figure 7. Partial dependence for selected features. These are average fitted-model responses and should be interpreted cautiously for correlated spatial inputs.',6.0)
para('Feature selection experiments showed that a top-12 operational feature set had mean two-fold grouped CV RMSE 8.4383 compared with 8.6211 for the all-candidate set. The apparent improvement is small and based on only two grouped folds. A separate radio-aware experiment produced substantially lower errors, but includes contemporaneous radio measurements that are likely unavailable or target-adjacent; it is not a fair replacement for the operational baseline. These exploratory results do not justify declaring a final selected subset without repeated validation and an agreed prediction-time feature contract.')
heading('11.4 Correlation versus causation',2)
para('Pearson correlation measures linear co-variation in the observed data. Permutation importance measures how much a fitted model’s test error changes after breaking a feature’s association with other inputs. Neither is a causal estimate. A geographic coordinate may be associated with signal because it identifies a serving cell, route, local obstruction or operator deployment; the data do not isolate these mechanisms. Similarly, the descriptive 4G/5G difference cannot be interpreted as a technology effect without controlling for location, cell, operator, hardware, frequency and collection design.')

heading('12. Identification of the Best-Performing Model',1)
para('Among the eight evaluated model versions, the baseline Random Forest is the empirical winner on the common held-out set. It has the lowest MAE (6.2477), MSE (67.1942) and RMSE (8.1972), and the highest R² (0.4250). Its slight advantage over the tuned Random Forest supports retaining the baseline configuration for this reported comparison. The conclusion is restricted to the candidate models, feature set, split and measurements used here; it is not evidence that Random Forest is universally best for mobile networks.')
para('The model’s strengths are nonlinear feature handling and its best observed held-out error among candidates. Its limitations are moderate explanatory power, residual bias at the extremes, concentration of the worst misses at the observed target maximum, spatial dependence, and a test set of only five sessions. The model is therefore suitable as a research prototype and comparative baseline, not yet as a validated operational coverage estimator.')

heading('13. Conclusion',1)
para('This project completed a local machine learning workflow for predicting the dataset field Level from available contextual and network features. The dataset contains 30,925 records and 51 fields, with no exact duplicate rows and no missing target labels. The preprocessing pipeline used a session-grouped holdout and fitted imputation, numeric clipping, robust scaling and categorical encoding on training data only. Five algorithm families were implemented and evaluated, with tuning applied to Decision Tree, Random Forest and linear SVR.')
para('The baseline Random Forest gave the best test results: MAE 6.2477, MSE 67.1942, RMSE 8.1972 and R² 0.4250. Tuning improved the Decision Tree, but did not improve the Random Forest or linear SVR on the held-out records. Residuals revealed positive average bias and a tendency to predict toward central values. Geographic coordinates were the strongest model-level predictors. These are predictive associations, not causal effects. Because the dataset does not define Level’s measurement units, and only five sessions were held out, the findings should be interpreted as preliminary and dataset-specific.')

heading('14. Recommendations and Future Work',1)
for x in [
 'Confirm the technical definition, units, calibration and valid range of Level from the dataset authors or original measurement documentation before describing the response as RSRP, RSSI or dBm.',
 'Repeat evaluation using multiple grouped splits or nested grouped cross-validation, and reserve a route, site, operator or time period as an external test when the deployment goal is known.',
 'Define the prediction-time feature contract. Keep contemporaneous signal measurements and downstream QoE/throughput fields out of an operational forecast unless they are genuinely available before the prediction.',
 'Investigate the 24 extreme-error records at the observed target maximum of −58.5 against raw logs and measurement procedures; retain or correct them only with documented evidence.',
 'Report errors by session, operator, technology, cell, mobility and target range, with uncertainty intervals and clear sample counts. The current analysis already indicates markedly different weak- and strong-range bias.',
 'Collect engineering predictors not present in this CSV, including distance to site, antenna height/azimuth/transmit power, frequency band, terrain/building clutter, indoor/outdoor condition, device model and weather/vegetation where relevant.',
 'Compare the machine learning models with a simple mean baseline and a propagation-model baseline such as a suitable ITU-R path-specific method, provided required site and terrain inputs are available.',
 'Use grouped feature selection and repeated validation before finalizing a smaller feature set. Treat correlated coordinates and identifiers carefully; assess spatial generalization rather than relying only on random row-level validation.',
 'Add SHAP analysis only after installing and documenting the optional SHAP dependency in a network-enabled environment. SHAP was not successfully run in the current environment; existing tree, permutation, PDP and local perturbation analyses are the reported explanation evidence.'
]: numbered(x)
para('Information to complete before submission: student name and ID; institution and department; supervisor; academic year/date; preferred university citation style and formatting template; confirmation of the Level field definition/units; and any required project-specific ethics, safety or data provenance statement. The current report does not invent these details.')

heading('15. References',1)
refs=[
'Ahmad Fauzi, M. F., Nordin, R., Abdullah, N. F., & Alobaidy, H. A. H. (2022). Mobile network coverage prediction based on supervised machine learning algorithms. IEEE Access, 10, 55782–55793. https://doi.org/10.1109/ACCESS.2022.3176619',
'Alimpertis, E., Markopoulou, A., Butts, C. T., & Psounis, K. (2019). City-wide signal strength maps: Prediction with random forests. In Proceedings of the 2019 World Wide Web Conference (WWW ’19). https://doi.org/10.1145/3308558.3313726',
'Breiman, L. (2001). Random forests. Machine Learning, 45, 5–32. https://doi.org/10.1023/A:1010933404324',
'Cortes, C., & Vapnik, V. (1995). Support-vector networks. Machine Learning, 20, 273–297. https://doi.org/10.1007/BF00994018',
'Kabeer, M., Nordin, R., Behjati, M., & Shaharuddin, F. Y. b. M. (2025). An urban multi-operator QoE-aware dataset for cellular networks in dense environments [Data set, Version 1]. Mendeley Data. https://doi.org/10.17632/dx5xyyfz2y.1',
'Kabeer, M., Nordin, R., Behjati, M., & Shaharuddin, F. Y. b. M. (2025). An urban multi-operator QoE-aware dataset for cellular networks in dense environments. arXiv:2506.22484. https://arxiv.org/abs/2506.22484',
'Le, T. G., Quach, H. T., Dao Le, T. T., & Tran, M. H. (2021). RSSI prediction using machine learning models. arXiv:2112.10957. https://arxiv.org/abs/2112.10957',
'ITU-R. (2025). Recommendation ITU-R P.1812-8: A path-specific propagation prediction method for point-to-area terrestrial services in the frequency range 30 MHz to 6 GHz. International Telecommunication Union. https://www.itu.int/rec/R-REC-P.1812/en',
'Scikit-learn developers. (n.d.). GroupKFold. Scikit-learn documentation. https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html',
'Scikit-learn developers. (n.d.). Permutation feature importance. Scikit-learn documentation. https://scikit-learn.org/stable/modules/permutation_importance.html',
'Scikit-learn developers. (n.d.). Partial dependence and individual conditional expectation plots. Scikit-learn documentation. https://scikit-learn.org/stable/modules/partial_dependence.html']
for i,ref in enumerate(refs,1):
    p=doc.add_paragraph(); p.paragraph_format.left_indent=Inches(.28); p.paragraph_format.first_line_indent=Inches(-.28); p.paragraph_format.space_after=Pt(7); p.add_run(f'{i}. {ref}')

heading('Appendix A. Reproducibility files',1)
para('The local project folder contains executable scripts and generated artifacts: preprocess_signal_strength.py, eda_mobile_signal_strength.py, feature_selection_analysis.py, compare_regression_models.py, tune_regression_models.py, evaluate_saved_models.py, analyze_best_model_predictions.py and explain_best_model.py. The corresponding outputs are stored in eda_outputs, feature_analysis, regression_comparison, tuning_results, evaluation_results, best_model_analysis and explainability_results. Local execution uses the supplied run_all_project.ps1 runner. SHAP is optional and unavailable in the executed environment.')
para('The numerical results in this report were transcribed from the saved project outputs. They should be regenerated if the dataset, code, Python package versions, random seed or modeling protocol changes.')

doc.core_properties.title = 'Implementation and Comparison of Machine Learning Algorithms for Predicting Mobile Network Signal Strength'
doc.core_properties.subject = 'BSc Electrical and Electronic Engineering project report'
doc.core_properties.author = '[Student name to be completed]'
doc.save(OUT)
print(OUT)

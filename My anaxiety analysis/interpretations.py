"""Interpretations for the notebook, based on its executed outputs."""

INTERPRETATIONS = {
    "naive": r"""
There are two problems here: strict date parsing stops with an error, while the permissive conversions can quietly lose or misread information. The strict parser stops immediately, so that problem is visible. The `mixed` mode is the dangerous one. It reads `12/11/2023` as **11 December** instead of 12 November, which creates a duplicate date and makes the calendar jump forward 30 days and then back 28. Later, when I build features like yesterday's anxiety, the rows around that date would quietly be wrong, and nothing would warn me. The number conversion throws away **15 values I actually wrote down**, 3 in every column.

These are the ones written as words, as fractions, or with units. After the conversion they look exactly like the days I left blank, which breaks my codebook's rule that blank means not recorded. Those 15 cells are only about 0.2% of the 6,844 recorded values. The date error has a wider reach: one misread date can affect every feature that looks back in time. So instead of trusting the defaults, I'm going to parse every cell myself, keep track of which rule handled it, and check the calendar after parsing.
""",

    "audit": r"""
All **6,900 measurement cells and 1,380 date cells** matched a rule, including the explicit missing-value rules, so nothing was left unparseable. Ten dates needed something other than the standard format, and **23 recorded values needed normalization or recovery**: 8 had extra spaces, 6 were number words, 5 were fractions, 3 had units, and 1 was the label Fair. I printed every fixed cell above so I could check each one by eye against the raw text. For example, `3/10` became 3 for anxiety and `0 session(s)` became 0 for exercise. The calendar check also passed, with 1,380 days in a row and no duplicates or gaps. That's an additional consistency check that `12/11/2023` means 12 November, because reading it the other way would have created a duplicate date and the check would have failed.
One limitation is that these rules only cover patterns that actually appear in this file. A new pattern, such as 5 out of 10, would be marked `unparseable` and stop the notebook at the assertion. I would then need to inspect it and decide whether to add a rule.
""",

    "ranges": r"""
Four values parsed fine but are outside their scale, so they're now marked as missing:
- **Sleep adequacy of 6** on 2024-06-02, when the scale only goes from 1 to 5.
- **Sleep quality of 0** on 2023-01-15, when the scale starts at 1.
- **Exercise of −1** on 2025-11-28. You can't do a negative number of workouts.
- **Anxiety of 11** on 2023-06-11, when the scale goes from 0 to 10. 

The other measurements cannot tell me what the intended anxiety rating was. This range check can only catch values that are impossible. If I wrote a 3 when I meant a 7, nothing in the data can catch that.
I'm keeping all four as missing values and not dropping any rows. Missing predictors may be filled later inside each training fold. Missing target ratings will be excluded after alignment, not filled.
""",

    "summary": r"""
I recorded **6,844** values. The default conversion would have kept 6,829 of them, my parser keeps all 6,844, and the range check removes the 4 impossible ones, which leaves **6,840**. Looking at whole days, **1,348 out of 1,380 (97.7%) have all five values**. Seven days are completely empty, in three short gaps of two or three days each. Anxiety, the thing I'm predicting, is missing on 8 days: those 7 plus the day with the 11. The empty days come in short streaks. That matters for persistence, because there may be no recorded value for the previous evening.

The file does not tell me whether those gaps were unusually good or bad periods. At the modeling stage, forecasts with a missing target rating will be excluded after alignment. Missing current anxiety or habits can remain as predictors and be handled using training-only information; they do not automatically make tomorrow's target unusable. The cleaned data is saved to `data/processed/anxiety_clean.csv`.
""",

    "timeseries": r"""
The first thing I notice is that my anxiety comes in waves, not random spikes. The rolling mean makes the rises and quieter stretches easier to see than the daily line alone. A sustained rise in the mean is different from an uninterrupted run of daily ratings above 6; I count those runs separately below. Many of these changes coincide with things I remember happening in my life, although those events are not measured here. **252 of 1,372 rated days (18.4%) were 6 or higher**, and they tend to come together. I count **60 "episodes"** of at least two high days in a row. Most of them last two days, and the longest lasted **10 days**. The yearly averages also give context for the later evaluation. 2024 and 2025 were calmer (averages of 3.34 and 3.37), but **the recorded part of 2026 has the highest average anxiety**, with an average of 3.99 and a quarter of days at 6 or above. In the earlier years that was 14–19%. (6 is a cutoff I picked myself. A different cutoff would change the number of episodes, but it wouldn't change the fact that high days cluster together.)
This changes two things in my plan:
1. Because I want a future forecast, the main split has to go in time order. Random splitting allows training on dates later than a validation forecast. I will measure any score difference, rather than assume shuffling must improve it.
2. My test period will be 2026, which has been harder than the years the model learns from. If the test error ends up worse than the validation error, that might reflect a real change in my life rather than a broken model.
""",

    "acf": r"""
Yesterday's anxiety has a correlation of **0.58** with today's. It drops to **0.42 after two days**, **0.33 after three**, and **0.08 after seven**. The association is still visible beyond yesterday. That makes recent averages worth testing alongside today's rating. It does not prove a particular memory mechanism or tell me which window predicts best. Slow changes between years can also affect correlations calculated over the whole series. After about a week the correlations are much smaller, roughly 0.02–0.06 at the displayed later lags. I have left off an independent-day significance band because the series is temporally dependent. My first reference will be **persistence**, predicting that tomorrow equals today. I'll compare lookbacks of 1, 3, 7 and 14 days using development results, rather than deciding from this plot alone.
""",

    "distributions": r"""
- **Sleep adequacy and sleep quality** use the whole 1–5 scale and are centered around 3 (averages of 3.25 and 3.35), so a model has variation to work with; whether it improves forecasts still needs testing.
- **Exercise** is basically yes or no. Almost every day is 0 or 1 session, and I only did 2 sessions on 37 of 1,366 days (average 0.50).
- **Social encounters** go from 0 to 5 but are usually 1 or 2 (average 1.77). Days with 4 or 5 are rare.
- **Anxiety** is skewed to the right. Most days are between 2 and 5 (average 3.56, median 3), with a thin tail up to 10.

This suggests two checks. First, both zero and one exercise session are well represented, but the two-session category is small. That limits conclusions about higher frequency; it does not make exercise generally uninformative. Second, my worst days (7 to 10) are rare, so the model won't have many examples of them. A model that minimizes squared error tends to pull its predictions toward the middle, so I will check whether it underestimates my worst days. I therefore report errors on high-anxiety days as well as the overall average.
""",

    "levels": r"""
Sleep shows the largest differences between habit levels. At sleep adequacy 1 versus 5, same evening means are **6.5 versus 1.4**, while next evening means are **5.4 versus 2.2**. The gap is smaller for the next evening: about **3.2 points rather than 5.1**. Sleep quality has a similar pattern: **7.1 versus 1.5** on the same evening and **5.4 versus 2.6** the next evening. Exercise and socializing show gentler differences. With no exercise versus one session, next-evening means are **3.7 versus 3.4**; two sessions also averages about 3.4. With zero versus 4+ social encounters, next-evening means are **4.0 versus 3.2**.

These are group descriptions, not effects of changing a habit. The counts matter. Sleep quality 1 has **53 same-evening ratings but 51 next-evening ratings**. Two exercise sessions has only **37 ratings for each evening**. A group mean based on fewer observations can be sensitive to a small number of days. No uncertainty intervals are estimated here. The orange sleep lines suggest a next-day association worth investigating, but today's anxiety is also related to both sleep and tomorrow's rating. Step 2 below groups days with the same current anxiety rating.
""",

    "holdfixed": r"""
On the same retained days, sleep adequacy has pooled Spearman correlation **−0.399**, compared with a weighted within-rating correlation of **−0.070**. Sleep quality changes from **−0.285 to +0.086**. Exercise changes from **−0.069 to +0.017**, and socializing from **−0.099 to +0.013**. The within-group averages are all closer to zero, although sleep quality also changes sign. For comparison with my earlier analysis, the table retains the correlations over all eligible pairs: **−0.418, −0.307, −0.076 and −0.117**, respectively. The plotted pooled values differ because both panels now exclude the same small groups. Each habit retains about **98.4% of its eligible pairs**. Ratings 9 and 10 today are excluded: they have only **16 and 6 complete pairs**. The within-group comparison therefore describes ratings 0–8 today, not the most extreme current ratings. Anxiety history is therefore an important reference for the models. This comparison alone cannot establish whether habits add forecasting value. The check holds only today's rating fixed, not earlier history, and an average can conceal different patterns across groups. A small rank correlation can also miss a nonlinear relationship. The positive sleep-quality average is not evidence that good sleep causes higher anxiety.
To answer the forecasting question, I need to compare history-only and lifestyle-augmented models on the same later dates. These descriptive plots cannot replace that comparison.
""",

    "weekday": r"""
Weekends look a bit calmer. Saturday averages 3.29 and Sunday 3.45, while weekdays are between 3.58 and 3.70. The gap between the highest and lowest day is 0.41 anxiety points. I treat this as a descriptive comparison, not an independent-day significance test. The difference is small beside my day-to-day spread (a standard deviation of 2.17), and comparing seven days gives several opportunities for a chance difference. I use a single `target_is_weekend` flag for the day I am predicting. All later ablations keep this calendar control, so they do not isolate its added value. Its inclusion is a simple design choice suggested by this descriptive exploration, which already includes 2026.
""",

    "wrapup": r"""
1. **The data is in good shape, and I can explain every cleaning step.** The parser kept all 6,844 recorded values, including the 15 the default conversion loses. The cleaner removed four invalid values; 97.7% of days are complete, and the calendar covers 1,380 consecutive days.
2. **My recent anxiety is a useful reference to test.** Yesterday's rating has correlation 0.58 with today's. Persistence and recent averages will show how far anxiety history alone can take the forecast.
3. **Sleep has the strongest same-evening association among these habits.** The lowest and highest sleep levels differ by about five points in same-evening anxiety. Exercise and socializing show smaller differences.
4. **The next-evening associations are smaller within groups with the same current anxiety.** This is a descriptive result, not proof of a causal pathway or evidence that habits cannot improve a model.
5. **The rules for the next step:** keep the calendar intact, use only information available by evening $t$, exclude missing targets after alignment, and evaluate models chronologically. I have already explored 2026 and will disclose that exposure.
""",

    "shortfall_example": r"""
With $\lambda=0.8$, the half-life is **3.11 days**. In the constructed example, one adequacy rating of 1 starts the score at 2 and it then decays. Three successive ratings of 1 give **2, 3.6 and 4.88** on the first three days, because each new contribution is added to what remains. This example explains how the score accumulates; it has not yet been fitted to anxiety. The small table uses $\lambda=0.5$ so I can check every step mentally. The first two ratings, 1 and 2, give scores 2 and 2. On the missing third rating, the observed score decays to 1 while missing-input weight rises to 1.

After the fourth rating of 4, they decay to 0.5 and 0.5. A decaying observed score therefore does not mean the unrecorded night was good. I'll keep both sleep columns as candidates and later compare forecasts with and without them. Whether the score helps is a separate forecasting question.
""",

    "feature_checks": r"""
The checks passed. The hand calculations match the builder, the targets point to the intended dates, and a window with no recorded anxiety stays missing with coverage zero. I also checked the missing-sleep bound by filling the unknown rating with each allowed endpoint in a test copy. The resulting score difference is exactly $2M_t$. Those fills are only for checking the formula; they never enter the modeling table. Changing future measurements left earlier features unchanged at all three cutoffs. Rebuilding from a prefix gave the same result, including across the July 2023 gap. Changing sleep adequacy tonight changed tonight's feature and left the preceding rows alone. These checks support the builder's alignment and arithmetic. I check fitted preprocessing separately, then measure forecast accuracy on later dates.
""",

    "feature_rows": r"""
The seven-day configuration leaves **1,365 forecasts and 17 input columns**, with targets from **8 January 2023 to 11 October 2026**. From the original 1,380 issue dates, six lack the initial lookback, one points beyond the file, and eight have a missing target. I keep **28 forecasts with a missing predictor**, including **four with no current anxiety rating**. Together they contain **41 missing predictor cells**. The missingness and coverage columns record those gaps, and imputation will happen during fitting. The features divide into **6 history, 6 sleep, 2 exercise, 2 socializing and 1 calendar column**. Nine are the core inputs in the equation; eight describe missingness or coverage. The dictionary keeps related columns together so that, for example, removing sleep later also removes its engineered companions. Nothing has been fitted yet.
""",

    "ridge_setup_demo": r"""
The bars separate the two costs: blue is training MSE, orange is the weight penalty, and their total is $J$. A and B have no blue segment because both fit these three example targets exactly. For A, the squared-weight sum is $2^2+0^2=4$. For B, it is $1^2+1^2=2$. At $\alpha=0.25$, sharing the same prediction contribution cuts the penalty from **1.000 to 0.500** without changing a forecast. C uses weights $(0.5,0.5)$ and predicts $2,3,4$ instead of $1,3,5$. Its residuals are $-1,0,1$, so MSE is $2/3\approx\mathbf{0.667}$. The smaller penalty, **0.125**, brings its total to approximately **0.792**. It saves on the weights but loses more in fit compared with B.
B has the lowest objective **among these three choices**. It is not necessarily the minimum over all possible weights. I also check that adding 2 to every target and to the intercept leaves the loss unchanged: the residuals stay the same, and the intercept should not enter the penalty. Ridge has to balance fit and penalty; shrinking a weight is only useful if that tradeoff improves the objective. The journal's overlapping inputs are not identical like these columns, so I should not expect their learned weights to be equal.
""",

    "split_results": r"""
There are **899 training, 184 validation and 282 final-evaluation forecasts**, adding up to 1,365. Training targets run from 8 January 2023 to 30 June 2025, validation covers July–December 2025, and final evaluation runs from 1 January to 11 October 2026.
""",

    "validation_baselines": r"""
**Persistence is the strongest validation baseline:** MAE **1.375**, compared with **1.815** for the training mean and **1.542** for the seven-day mean. Its RMSE is **1.804**, showing the influence of larger misses. The seven-day mean's skill is **−0.121**, or about **12.1% higher MAE** than persistence. Replacing today's rating with a smoothed average did not help here. Ridge may still benefit from combining that average with today's rating; that is a different use of history. There are no missing current ratings or entirely missing seven-day windows in this validation block, so the fallback rules do not affect these scores. The earlier checks cover their behavior around gaps elsewhere. The models therefore need to improve on **1.375 MAE** over these same 184 targets.
""",

    "c3_results": r"""
On the matched **745 forecasts**, shuffled ridge has MAE **1.3803** and expanding ridge **1.3984**. The target dates run from 12 June 2023 to 30 June 2025. Shuffling looks better by **0.0181 points**, about 1.3% of the temporal MAE. The score difference is small. The timing checks show a more fundamental problem with the shuffled protocol. For **99.9%** of the scored shuffled forecasts, fitting used a label observed after issue time. For **79.1%**, the held-out target also appeared in a later fitting input. Both rates are **0%** for expanding CV. Learning the scaler within training does not remove this access to future information.

I cannot attribute the whole MAE gap to temporal dependence. Expanding fits grow from **154 to 750 rows**, while shuffled fits contain **719 or 720**. They also draw on different periods. The comparison does not establish significance or a universal amount by which shuffling improves scores. On the valid temporal forecasts, persistence has MAE **1.5168**, the seven-day mean **1.5785**, and the training mean **1.6842**. Ridge's **1.3984** is about **7.8% lower than persistence** on those same dates. It is a promising diagnostic result, but the history-only ablation is still needed to see whether habits contributed. These are training-CV results. Comparing them directly with validation persistence's **1.375** would mix dates. I keep the forward-in-time procedure and tune ridge next.
""",

    "ridge_tuning": r"""
The selected alpha is **0.0316228**, with pooled CV MAE **1.39774**. For the 899-row refit this becomes sklearn alpha **28.4289**. The minimum is shallow: near-zero alpha gives about **1.39903**, only **0.00129 points** worse. Very strong regularization eventually raises MAE to **1.66723**. The search gives a reproducible setting, although the shallow minimum suggests nearby penalties perform similarly. The faint curves show individual folds, whose dates and fitting sizes differ. They are not confidence bands. The RMSE column need not choose the same alpha because selection used MAE. The selected CV minimum also benefits from that search, so the later validation result is a separate development check.
""",

    "ridge_validation": r"""
On the **184 validation forecasts**, ridge has **MAE 1.2955, RMSE 1.6293 and $R^2=0.3445$**. Persistence has MAE **1.3750**, so the reduction is **0.0795 anxiety points**, or about **5.8%**. Ridge also beats the two mean baselines here.
The skill calculation is $1-1.295514/1.375\approx0.0578$. An average miss of 1.30 points gives the error a scale I can relate to my ratings; it does not describe the size of every miss. RMSE emphasizes the larger ones. Positive $R^2$ uses a different reference: the validation targets' own mean.
No raw ridge prediction falls outside 0–10, and no clipping is applied. The preprocessing checks pass too. This is encouraging for the full model, but it still does not tell me what the habits added. A tuned model using only anxiety history could also beat persistence. Section 12 makes that comparison. The point scores alone do not establish that this difference would persist in another period.
""",

    "ridge_time_plot": r"""
Ridge follows the broad changes, but its predictions are less extreme than the observations. Several high ratings around the September and November rises sit above the blue line, while forecasts in quiet runs often stay above zero. Persistence can follow a sustained level closely but lags a sudden change because it copies the previous rating. The next view groups errors by observed anxiety level to show which days are hardest to predict.
""",

    "ridge_level_errors": r"""
The improvement in average error hides a problem at the ends of the scale. On **24 zero-rating days**, ridge overpredicts by **2.453 points on average**. At observed ratings **6, 7 and 8**, its mean biases are **−1.471, −2.702 and −3.037**. There are only **four level-7 days and five level-8 days**, and no validation targets at 9 or 10, so the high-level estimates have limited support. The predictions look smoothed toward the middle. Squared-error fitting, regularization and missing information could all contribute; this plot cannot separate their roles. Since these groups use the eventual outcome, I cannot apply them tonight as a warning rule. Section 14 checks advance warnings separately.
""",

    "ridge_calibration": r"""
The **2–4 forecast bin** contains **117 days**, with mean prediction **2.916** and mean observation **2.581**. The **4–6 bin** contains **36 days**, with means **4.732** and **4.389**. Both overpredict their bin average by about **0.34 points**. The lowest bin has **29 days** and a smaller gap of **0.057**. Only **two forecasts** fall between 6 and 8, and none reaches 8. Agreement near the diagonal with two observations gives little assurance about high forecasts. This helps explain the previous error plot. A severe outcome given a moderate prediction appears in a moderate **forecast** bin here and a high **observed-rating** group there. These two groupings answer different questions, and neither average describes every individual day.
""",

    "ridge_scratch_convergence": r"""
The finite-difference check passed. On the journal inputs, gradient descent converged after **556 updates**, with step size about **0.119452** and maximum gradient component **$9.8\times10^{-11}$**, below the $10^{-10}$ tolerance. The objective reaches the direct solution in the upper plot. Later changes look flat on that scale, but the log-gradient plot shows convergence continuing. The code also checks that recorded loss does not increase beyond rounding tolerance. The maximum validation prediction difference from sklearn is about **$1.41\times10^{-10}$ rating points**. The remaining numerical differences are tiny compared with the whole-point ratings in the journal.
""",

    "ridge_scratch_coefficients": r"""
The three solvers agree to the displayed precision, and the coefficient, intercept and prediction checks pass. Each gives validation **MAE 1.295514** and **RMSE 1.629257**. The implementations recover the same ridge fit, so their forecast scores agree. The intercept is **3.57842**, the fitting target mean at centered inputs. Current anxiety has weight **0.8223**, the three-day mean **0.5298**, and the seven-day mean **−0.1106**. Because those histories overlap, the last sign describes a conditional adjustment after the other summaries are included. For example, raising standardized current anxiety by one, with the other inputs fixed, raises the prediction by **0.8223 points**.

On the raw scale the change is $w_j\Delta v_j/s_j$. In a real record, changing today's anxiety also changes the rolling means, so a single coefficient does not give the entire change in prediction. The zero-input reference is the vector of fitting means. That need not be an actual evening, especially for binary columns. The habit coefficients are conditional in the same way. Sleep adequacy is **−0.0280**, sleep quality **+0.1474**, exercise **+0.0215** and socializing **+0.0436**. The positive sleep-quality sign differs from its pooled association in Section 5 because the target timing and conditioning are different.

These are jointly fitted, regularized weights, not effects of changing a habit. The ablations will test whether the inputs help predictions, and Section 15 examines their uncertainty. Missingness coefficients describe recording patterns. For a nonconstant binary input, its full 0-to-1 change is $w_j/s_j$, not simply $w_j$.
""",

    "c4_forecasts": r"""
All configurations use **888 fitting targets, 17 January 2023–28 June 2025**, and **184 validation targets**. The date audit confirms that the fitting labels are available even for the first three-day forecast. For tomorrow, $k=3$ gives the lowest validation MAE, **1.2931**. The values for $k=1,7,14$ are **1.2999, 1.2961 and 1.2959**. Three days beats seven by only about **0.003 points**; that is too small to treat as a convincing window preference. All four beat same-date persistence at **1.3750**.
Three days ahead, $k=7$ gives **1.6121**, while fourteen days gives **1.6695**. Horizon-matched persistence has **1.7880**, so the weekly model's skill is about **9.8%**. Its absolute error is still larger than tomorrow's. The three-day seven-day-mean baseline is **1.7345**, using history available at the earlier issue dates. For the next-day question, I report three days as the smallest validation error and keep seven as the reference for the following ablation. Alpha was retuned for each candidate, so the table compares complete procedures rather than a window change with all weights held fixed.
""",

    "c4_same_day": r"""
The same-evening lifestyle/calendar model has **11 inputs**, validation **MAE 1.0637, RMSE 1.3176 and $R^2=0.5713$**. Its **41.5% skill uses the training mean as reference**, not persistence. All four lookbacks give identical input values on the common dates once history is removed. The result fits the same-evening associations in Section 5. It does not solve the next-day task, and the recording order is uncertain. I report it separately from the next-day forecast results.
""",

    "c1_results": r"""
**History plus calendar does better than full ridge in this comparison.** Its MAE is **1.3873**, compared with **1.4134** for the full model, on the same **745 outer forecasts**. Both beat persistence at **1.5168**, with skill about **8.5% and 6.8%**. Lifestyle plus calendar alone gives **1.5405**, slightly worse than persistence. This comparison separates the added habits from the richer history summaries. Adding recorded lifestyle inputs increases MAE by about **0.0261 points** here. The difference is small, but it gives me no evidence of an improvement for this ridge procedure. Removing sleep, exercise or socializing gives MAE **1.4059, 1.3995 and 1.4112**.

Their reduced-minus-full differences are **−0.0075, −0.0139 and −0.0022**. None of those removals hurts average accuracy in this experiment. The smaller models were refitted and retuned; this is not the effect of setting one existing coefficient to zero. The socializing comparison shows why the size of each error matters as well as the number of wins. The full model wins on about **54.2%** of dates but still has slightly higher MAE: the losses on the other dates are larger. Alpha changes across outer folds because their earlier fitting periods differ. The nested **1.4134** also need not equal Section 9's selected CV minimum of **1.39774**.

Here each outer target is scored using an alpha chosen without it; there the same CV targets helped choose alpha. Neither is directly comparable with the later validation MAE **1.2955**, which concerns different dates. For this seven-day, next-day ridge setup, the recorded habits have not improved on history and calendar in nested training CV. That does not test every possible representation or establish what changing a habit would do. Next I repeat the habit comparison using a forest, which can fit thresholds and interactions.
""",

    "forest_ablation": r"""
The selected **full forest** has validation MAE **1.3171**, using **60 trees, depth 3, leaf size 20 and 80% feature sampling**. History plus calendar gives **1.3267**, only **0.0096 points** higher. Removing sleep, exercise or socializing gives **1.3196, 1.3216 and 1.3209**. Those small changes suggest little additional lifestyle value in this validation period. Depth 3 permits at most eight leaves per tree. With 17 inputs, feature sampling starts with $\lfloor0.8\times17\rfloor=13$ candidates at a node and can inspect more if needed for a valid partition. This is a constrained nonlinear fit. Leaf support and averaging can make it steadier, but also smooth peaks.

Lifestyle plus calendar alone gives **1.5049**, worse than persistence's **1.3750**. Recent anxiety remains important in this family too. The full forest has about **4.2% skill** against persistence, while full ridge's validation MAE is **1.2955**. The more flexible model did not improve this validation score. The slightly different ranking from Section 12 concerns another model, period and selection procedure. I carry full forest forward as the documented development choice, without treating these tiny feature-removal differences as causal effects or statistically established gains.
""",

    "forest_scratch": r"""
The split, weighted-tree, reproducibility, averaging and OOB checks pass. The scratch forest has validation **MAE 1.3256**, compared with sklearn's **1.3171**; RMSE is **1.6807 versus 1.6686**. They are similar but use different random ensembles, so identical predictions are not expected. All **899 fitting rows** have OOB coverage. Scratch OOB $R^2$ is **0.2942** and sklearn's **0.2887**. Those are random-exclusion diagnostics within training. I retain sklearn as the main forest reference; the OOB score was not my selection criterion.
""",

    "final_scorecard": r"""
The final comparison uses **1,083 fitting targets and 282 observed 2026 targets**, covering **1 January–11 October**. The two absent ratings stay as calendar gaps in the figures and are excluded from every score. **Ridge has the lowest reported MAE, 1.5373**, against persistence's **1.6206**: about **0.0833 points**, or **5.1%**, less average absolute error. The sklearn forest gives **1.5460** and **4.6% skill**, while the scratch forest gives **1.5415** and **4.9% skill**. All three also improve RMSE over persistence. The difference between ridge and the library forest is only **0.0087 points**, much smaller than a typical miss.

That is too small a gap to establish a reliable ranking of the model families. Likewise, $1-1.5373/1.6206\approx0.0514$ measures relative error reduction, not a chance of success or a 5.1-point change in anxiety. Both selected feature sets are full. In the later validation comparison, history-plus-calendar ridge gave **1.3121**, compared with full ridge's **1.2955**, even though history won the nested training comparison. Because the ranking changes, I cannot attribute the final gain over persistence to habits alone. This scorecard has no new final-period history-only ablation. The training mean and weekly mean give **1.9734 and 1.8356 MAE**.

Persistence remains a much stronger benchmark. Final errors are higher than validation errors for the main procedures. The higher share of severe ratings in 2026 is relevant context, but it does not establish the reason for the increase in error.
""",

    "final_error_patterns": r"""
The models follow broad changes but smooth the extremes, as on validation. The plots retain the two missing-target gaps instead of connecting invented observations through them. On **23 zero-rating days**, ridge overpredicts by **2.684 points on average** and the forest by **2.801**. On the **15 level-8 days**, their biases are **−2.296 and −2.488**. On the **seven level-9 days**, they are **−3.599 and −3.453**. There are just **two level-10 days**, so the most extreme group averages are especially fragile. The lower overall MAE does not extend to accurate predictions of severe-day ratings. These groups are formed after seeing the outcomes. Whether a forecast still issued a useful warning is a separate question, using the cutoffs fixed earlier.
""",

    "final_warnings": r"""
There are **72 high days among 282 targets (25.5%)**. The validation-selected cutoffs are approximately **4.411 for ridge, 4.413 for the forest and 6 for persistence**. Ridge warns on **91 days**: **51 true positives, 40 false positives and 21 misses**. Its precision is **56.0%** and recall **70.8%**. Persistence warns on **72 days**, with **46 true positives, 26 false positives and 26 misses**, giving **63.9% precision and recall**. The forest has **49 true positives, 38 false positives and 23 misses**, or **56.3% precision and 68.1% recall**. Ridge catches five more high days than persistence, at the cost of fourteen more false alarms. Persistence has the higher final F1: **0.6389**, compared with **0.6258 for ridge and 0.6164 for the forest**. The preferred rule depends on the tradeoff, not just which recalls more days.

Ridge's count table is:

| Ridge decision | Observed rating ≥6 | Observed rating <6 |
|---|---:|---:|
| Warning | 51 true positives | 40 false positives |
| No warning | 21 false negatives | 170 true negatives |

Precision is $51/(51+40)$, recall $51/(51+21)$ and F1 $102/(102+40+21)\approx0.6258$. The 170 true negatives give a false-alarm rate of $40/(40+170)\approx19.0\%$ among days below 6. They do not enter F1. Of the **15 qualifying observed episodes**, persistence covers **15**, ridge **14** and the forest **13**. Persistence can cover a run by warning on its second day, so its perfect coverage is easy to overread. The runs contain **60 of the 72 high days**. The remaining 12 still count in day-level recall but are not in qualifying two-day runs. Episode recall gives the fifteen runs equal weight instead of letting the longest dominate.

Observed-onset hits are **1/15, 6/15 and 5/15** for persistence, ridge and forest. Persistence's one hit needs particular care: the run beginning **5 April** follows missing ratings on **3–4 April**, while **2 April was rated 8**. Its fallback carries that 8 forward. This is a warning for a resumed recorded run, not evidence of predicting a genuinely new episode. With only fifteen runs and ambiguous gap boundaries, I would not treat these results as dependable episode anticipation. The result is a modest forecasting gain with a substantial false-alarm tradeoff. I leave the cutoffs fixed.
""",

    "uncertainty_results": r"""
The strongest positive slopes describe recent anxiety. Current anxiety is **0.8331**, with credible interval **[0.6335, 1.0327]** and block interval **[0.6343, 1.0121]**. The three-day mean is **0.4930**, with intervals **[0.2778, 0.7083]** and **[0.2952, 0.6864]**. Both methods keep those signs positive. The seven-day mean's intervals cross zero, which does not make the whole weekly history representation useless. Most habit slopes are small or unresolved: sleep adequacy **−0.1085**, exercise **0.0032**, socializing **0.0275** and shortfall **0.0377**, all per development standard deviation. Both interval types cross zero for each. Sleep quality needs a closer look.

Its slope is **+0.1700**, with credible interval **[0.0383, 0.3017]** and block interval **[0.0387, 0.2945]**. The sign remains positive despite the negative pooled association in Section 5. Here the model predicts the next evening while conditioning on current anxiety, overlapping summaries and the other inputs. Conditioning, shared information and target timing can change the sign. The calculation does not identify which mechanism is responsible or show that better sleep causes more anxiety. The ablations, not this sign, assess added forecasting value.

The bootstrap is **not consistently wider**. Its width is about **0.95 times** the posterior width for current anxiety, **0.97** for sleep quality and **1.09** for exercise. The sleep-adequacy missingness flag is more sensitive at about **1.59**, and its block interval crosses zero while its credible interval does not. Residual correlations at lags **1, 7 and 14 are about 0.017, 0.030 and −0.005**. Raw ratings can be strongly autocorrelated while fitted residual correlations are much smaller. That does not prove independent Gaussian errors or exclude longer-range dependence, but it does not support my initial expectation that all block intervals would be wider.

The bootstrap uses **1,089 calendar positions, including six missing targets**. Replicates contain **1,070–1,089 usable pairs**, with median **1,083**. Median interval widths at **7, 14 and 28 days are 0.2869, 0.2843 and 0.2952**. Each run has three slopes excluding zero, but equal counts do not establish identical endpoints or feature-by-feature sensitivity. The smaller sensitivity runs also have more simulation variation. The stable history slopes agree with what I saw in the forecasting comparisons. The conditional sleep-quality sign is worth reporting, but it gives me no basis to reverse the ablation conclusion or change a habit on the strength of that coefficient.
""",

    "audit_method_results": r"""
Both feature sets select **$\gamma=0.01$**. History/calendar median regression has validation **MAE 1.2928**, compared with full ridge's **1.2955**. The gain is only **0.0027 points**, about **0.2% of ridge's MAE**. Full median regression is slightly worse at **1.3004**, so adding habits does not improve this comparison either. I would keep median regression as a candidate for a future evaluation, but this small validation difference does not justify replacing the selected model. The gap may change with the period or search, and I have not estimated its paired-error uncertainty. Comparing history median regression with full ridge also changes inputs, loss and penalty together.

I cannot credit the small difference to the loss alone, and neither new candidate has an independent final score. The training median gives validation MAE **1.6141**, better than the training mean's **1.8153** but worse than persistence's **1.3750**. A better constant benchmark therefore leaves the main history-based challenge in place. Its CV and validation scores concern different dates, just as the other baseline scores do.
""",

    "median_scratch_results": r"""
The small outlier examples pass at zero and positive penalty. On the real fitting data, the final objective gaps are approximately **$7.66\times10^{-7}$** for history/calendar and **$4.31\times10^{-7}$** for full inputs, below the $10^{-6}$ tolerance. The fits take **5,925 and 20,025 updates**. Maximum validation prediction differences from sklearn are about **0.000085 and 0.000794 points**. Scratch MAEs are **1.292769 and 1.300366**, against library values **1.292769 and 1.300354**. These small discrepancies reflect finite numerical tolerance; they do not represent an improvement in forecasting. The training objectives agree within tolerance, and the dual bound checks proximity to an optimum. Both implementations leave 2026 outside this additional model check.
""",

}

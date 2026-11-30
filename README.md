# Predicting Track Popularity on Last.fm

What makes a music track popular? In this project I collected data about 12,035 tracks from the public Last.fm API and used linear regression to find which factors are linked to the number of plays of a track.

**Main result:** A linear regression for the logarithm of the play count explains about 71% of the variation (**test $R^2 = 0.71$**) on artists the model has not seen. The size of the artist's audience and the track information on Last.fm (tags, description, album) matter most; the title of a track adds almost nothing.

This is a course project for **SDS307 Modern Regression Analysis** (SDU University). The full report is in [`report.pdf`](report.pdf).

---

## Question
How well can the number of plays of a track on Last.fm be predicted from information about the track and its artist, and which factors matter most: the artist's audience, the track information on Last.fm, the genre or the title?

---

## Data
- **Source:** Last.fm public API (`tag.getTopTracks`, `track.getInfo`, `artist.getInfo`), collected on October 7, 2026.
- **One row** is one track.
- **Size:** 12,035 tracks by 2,514 artists from 14 genre tags; 27 columns in the dataset, 23 features after cleaning.
- **Target:** `playcount`, the number of plays of a track. It is very skewed, so the models use $\log(1 + \text{playcount})$.
- **Features:** Title (length, flags), artist name, track information (duration, album, tags, description), artist statistics (listeners, plays), and the genre tag.
- **Dataset:** [`lastfm_tracks_public.csv`](lastfm_tracks_public.csv) in this repository (track and artist names are replaced by numeric IDs).
- **Terms of Use:** The data come from Last.fm and were used only for a university course project. Please read the Last.fm API Terms of Service before you reuse them.

---

## Method
I used **linear regression (OLS)** because the goal is not only to predict but to *explain*: each coefficient shows how a factor is linked to popularity, and `statsmodels` gives confidence intervals and tests for every effect.

1. **Collection (`scraper.py`):** Three API methods, one request per second, results saved after every request so the collection can continue after a break.
2. **Cleaning (`cleaning.py`):** Removed 9 features that carry no information (constant or almost constant), filled the 321 missing durations with the training median, kept the raw data unchanged.
3. **Analysis (`analysis.ipynb`):**
   - Log transformation of the target and of two skewed features;
   - Split 80/20 by artist, so no artist is in both the training and the test set;
   - Linear regression (OLS) with `statsmodels` and `scikit-learn`, genre as dummy variables;
   - Comparison of feature groups, a check for leakage, and diagnostics (residual plot, Q-Q plot, VIF, Breusch–Pagan test).

---

## Results

| Model | Features | Test $R^2$ |
| :--- | :---: | :---: |
| Baseline (training mean) | 0 | -0.006 |
| **A:** Title and artist name | 10 | 0.012 |
| **B:** A + artist statistics | 15 | 0.421 |
| **C:** B + track information | 20 | 0.651 |
| **D:** C + genre and rank (full model) | 34 | 0.714 |
| **Final model** (D without two repeated features) | 32 | **0.711** |

### Key plot

![Final Model Coefficients](fig7_final_coefficients.png)

*The strongest coefficients of the final model with 95% confidence intervals. Being on an album, having user tags and a larger artist audience go with more plays; some genres (R&B, reggae, blues) have fewer plays than the reference genre (alternative).*

![Artist Reach Scatter Plot](fig6_artist_reach_scatter.png)

*(Additional figures: `fig1_target_distribution.png` and `fig5_residual_diagnostics.png` are available in the repository.)*

---

## Key Findings
- **The artist matters most:** Artist statistics raise the test $R^2$ from `0.01` to `0.42`. An artist audience that is 10% larger goes with about 4% more plays of a track.
- **Track information on Last.fm matters next:** Tracks with tags have about 3.3 times more plays ($R^2$ rises from `0.42` to `0.65`). This is an association, not a cause: tags exist mostly for tracks that are already popular.
- **The title explains almost nothing:** Title and artist-name features alone give $R^2 = 0.012$.
- **A random split would be too optimistic:** It gives a test $R^2$ of `0.751` instead of `0.714`, because the same artist appears in both parts.
- **Prediction granularity:** A typical prediction is off by a factor of about 2.2, so the model is good for a rough comparison of tracks, not for exact forecasts.

---

## What Did Not Work
- **Low-variance features:** Some artist features (number of similar artists and tags, biography) were the same for almost all artists and were removed.
- **Page-level rank:** The variable `rank_in_genre` is the position on a page of the tag list (1 to 50), not the real rank in the genre.
- **Multicollinearity:** Two features repeated each other (`has_wiki` and `log_artist_playcount`); one of them even got a wrong sign. After removing them the largest VIF fell from `70.6` to `6.4` at almost the same accuracy.
- **Diagnostics:** The error variance is not constant and the residuals are not normal, so $p$-values should be read with care.

---

## Limitations
- The tracks come from top lists of tags, so popular tracks are over-represented and the results do not describe all tracks. Genre sizes depend on how the data were collected.
- The effects are associations, not causes.
- The data are one snapshot (October 2026) without release dates.
- Rows of the same artist are not fully independent (about 4.8 tracks per artist).

---

## What I Learned
How evaluation design can inflate results: splitting tracks randomly instead of by artist made the model look better than it really is (R² 0.751 vs 0.714). I also learned to check model assumptions and multicollinearity instead of trusting the coefficients blindly.

---

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook analysis.ipynb

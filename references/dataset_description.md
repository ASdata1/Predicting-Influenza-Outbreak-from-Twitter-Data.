# Dataset description (as supplied with `influenza_outbreak_dataset.mat`)

Verbatim description of the prediction task and variables, provided with the raw dataset.

> The input of the prediction task is the set of the keyword counts for all the tweets in a
> state in a week. The output is the occurrence of influenza outbreak for the specific state
> in the next week, which is zero if no event in the next week; or one, otherwise. Here are
> the briefs of all the variables:
>
> - `flu_locations`: a list of states.
> - `flu_keywords`: keyword list.
> - `flu_X_*`: input data for all the locations and all the weeks.
> - `flu_Y_*`: output data for all the locations and all the weeks.
>
> 525 keywords specified in the variable `flu_keywords` in the data

On the outbreak definition (also supplied):

> For influenza activity, there are four levels of flu activities from minimal to high
> according to CDC Flu Activity Map. An influenza outbreak occurrence is indicated if the
> activity level is high.

## Notes where the data differs from this description

Observations from `notebooks/1.0-as-initial-data-exploration.ipynb`; see `CLAUDE.md` for how
they affect modelling.

1. **The variable is named `flu_locs` in the file**, not `flu_locations`.
2. **X rows are days, not weeks.** Counts differ from row to row inside a single label week,
   and total tweet volume has a day-of-week cycle (two adjacent `day % 7` positions run ~25%
   lower). Each label week covers 7 consecutive rows: 1095 train rows = 157 weeks,
   485 test rows = 70 weeks.
3. **Y is constant within each week**, consistent with one weekly label broadcast over the
   week's days. All 153 complete outbreak runs are exact multiples of 7 days. Label changes
   occur only at `day % 7 == 0` (train) and `day % 7 == 3` (test).
4. **X has 545 columns but only 525 keywords are named.** The 20 unnamed columns come first
   (columns 0-19) and are undocumented. They are same-day values that never decrease left to
   right within a row, correlate with flu tweet volume (0.63 to 0.88 with `kw_flu`), and are
   *not* CDC activity levels (range 0-374, and they predict `outbreak` at only ~0.70 AUC).
5. **The one-week lead could not be verified from the data.** Because the label is strongly
   autocorrelated and tweet volume ramps smoothly through a season, same-week and next-week
   alignments score almost identically (weekly correlation with `kw_flu`: 0.232 vs 0.225).
   The description above is therefore taken as authoritative.

// Short application prompts complement the worked datasets and the Python examples.
export const applications: Record<string, string> = {
  algebra:
    "A recommendation engine can represent a user and an item with vectors. Their dot product sums the contributions of shared interests. The result is a ranking score, not necessarily a probability.",
  probability:
    "For a hypothetical screening study, compare the proportion of positive tests among cases with the proportion of actual cases among positive tests. Bayes’ theorem connects them through prevalence.",
  statistics:
    "A quality engineer can compare batch means, standard deviations and confidence intervals for part dimensions. A stable average can hide a sharp increase in spread.",
  calculus:
    "A researcher can differentiate a simulated pricing function with respect to one input while holding the others constant. This measures local sensitivity and says little about large shocks.",
  gradient:
    "A language model can adjust millions of parameters using gradients averaged over a small batch of text examples. Vary the rate here to see why training can become unstable.",
  prepare:
    "If a missing sensor field means the machine was offline, add a missing-value flag before filling the field. This preserves information that a replacement value alone would erase.",
  scale:
    "For a customer search tool, comparing spend in rupees with visits per month can overwhelm the visit signal. Standardize each measurement with its own training statistics before measuring distance.",
  split:
    "To estimate performance on a new hospital, keep all records from that hospital out of training. A random patient split would answer a different question about familiar sites.",
  linear:
    "For a building, estimate electricity usage from operating hours. The intercept approximates the baseline load and the slope estimates additional usage per hour.",
  multiple:
    "In a simulated two-factor study, regress asset returns on market and size factors. Holding one factor fixed reveals the fitted sensitivity to the other.",
  polynomial:
    "A manufacturer could model yield against temperature. Compare degree one and degree two when the process has an interior optimum.",
  ridge:
    "A hypothetical demand model may use several strongly related price indicators. L2 regularization can reduce instability when new data alter their individual correlations.",
  lasso:
    "For a text classifier’s auxiliary regression task, predict document length from many word counts. A sparse fit can identify a small predictive subset, though a different sample may select different words.",
  logistic:
    "When campaign capacity is limited, rank response scores and inspect precision among the selected contacts. A low cutoff can add many calls even if it captures more responses.",
  knn: "A handwriting recognizer can compare shape descriptors with stored examples. Look at the actual neighbors to investigate a confusing digit.",
  tree: "A production-line monitor can divide sensor readings by thresholds and show the exact sequence of tests that flagged a part.",
  forest:
    "An item recommendation experiment can combine many user–item decision trees. Vary the number of trees and check whether the predicted click fraction stabilizes.",
  svm: "A manufacturing lab can classify wear patterns using two vibration summaries. Inspect points within the margin and test whether a curved kernel reduces validation errors.",
  bayes:
    "A mail filter can combine evidence from link density and a promotion score. Similar features may repeat the same signal and overstate confidence.",
  kmeans:
    "Describe visit frequency and spending in customer segments with one centroid per group. Compare how the typical profile changes when a group is split.",
  hierarchical:
    "For catalog navigation, merge similar products into families. Changing the linkage can change whether one unusual product joins a nearby group or stays separate.",
  dbscan:
    "A simulated payment review system can surface isolated amount and timing combinations. Inspect the nearby observations before deciding what a flag means.",
  pca: "Reduce correlated readings from two environmental sensors to one index. The perpendicular reconstruction errors quantify what the index discards.",
  network:
    "In a hypothetical visual inspection system, hidden layers can combine simple measurements into nonlinear fault patterns. Compare the same model on clean and noisy samples.",
  activation:
    "A document classifier can use ReLU in hidden layers and softmax to turn several category scores into a distribution over mutually exclusive labels.",
  cnn: "An edge filter can highlight scratches in a grayscale image of a manufactured part. Compare a vertical and a horizontal filter on the same pixel patch.",
  rnn: "For a stream of vibration readings, carry the previous hidden state into the next step. Change an early measurement and see how much of it survives to the end.",
  evaluation:
    "A review queue has a limited capacity. Compare the false-positive count against the number of relevant cases captured as the cutoff changes.",
  errors:
    "For weekly demand forecasts, MAE estimates typical absolute units missed. RMSE places additional weight on weeks with extreme shortages or overestimates.",
  validation:
    "Compare polynomial degrees on repeated folds of a development set. Choose one degree using the mean fold error, then report its result on a separate test set.",
  q: "A warehouse robot simulator can reward reaching a shelf and penalize collisions. A greedy route after training tests whether the agent learned a useful policy.",
};

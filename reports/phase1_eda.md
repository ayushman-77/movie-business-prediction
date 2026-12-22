# Phase 1 EDA: Indian Cinema (TMDB 930k Dataset)

## 1. Hindi vs. Non-Hindi Indian Movies
| Metric | Hindi | Non-Hindi (All) |
| :--- | ---: | ---: |
| total_movies | 8,368 | 23,952 |
| movies_with_revenue | 462 | 690 |
| pct_with_revenue | 5.52 | 2.88 |
| movies_with_budget | 651 | 1,331 |
| movies_with_votes_ge_10 | 1,259 | 1,474 |
| median_revenue_nonzero | 4,858,821.0 | 945,000.0 |
| mean_revenue_nonzero | 13,265,709.149350649 | 15,241,255.317391304 |
| median_budget_nonzero | 1,288,420.0 | 70,000.0 |
| median_roi | 1.900929411764706 | 2.0 |
| mean_rating_votes_ge_10 | 6.156 | 6.451 |
| std_rating_votes_ge_10 | 0.928 | 0.992 |
| median_vote_count_rated | 29.0 | 18.0 |

## 2. Non-Hindi Language Tiers
| Tier | Total Movies | Revenue > 0 | Votes >= 10 | Median Revenue (USD) | Mean Rating (Votes >= 10) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Other_India_CoProd | 3,208 | 160 | 149 | $11,358 | 6.27 |
| Tier_1_South | 13,771 | 423 | 1,233 | $2,000,000 | 6.44 |
| Tier_2_Mid | 4,972 | 92 | 86 | $273,000 | 6.93 |
| Tier_3_Niche | 2,001 | 15 | 6 | $25,000 | 6.73 |

## 3. Top Non-Hindi Languages Breakdown
| Code | Language | Tier | Total | Revenue > 0 | Votes >= 10 | Median Revenue | Mean Rating |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `ta` | Tamil | Tier_1_South | 4,920 | 145 | 492 | $1,500,000 | 6.47 |
| `ml` | Malayalam | Tier_1_South | 4,042 | 158 | 459 | $1,100,000 | 6.56 |
| `te` | Telugu | Tier_1_South | 3,054 | 85 | 254 | $5,800,000 | 6.11 |
| `en` | en | Other_India_CoProd | 3,007 | 154 | 134 | $10,000 | 6.25 |
| `bn` | Bengali | Tier_2_Mid | 2,681 | 47 | 63 | $190,000 | 6.96 |
| `kn` | Kannada | Tier_1_South | 1,755 | 35 | 28 | $4,936,739 | 7.03 |
| `mr` | Marathi | Tier_2_Mid | 1,304 | 17 | 11 | $635,082 | 6.87 |
| `or` | Odia | Tier_3_Niche | 1,065 | 0 | 0 | $0 | 0.00 |
| `pa` | Punjabi | Tier_2_Mid | 705 | 24 | 10 | $313,189 | 6.93 |
| `ur` | Urdu | Tier_3_Niche | 388 | 4 | 2 | $12,575 | 6.60 |
| `ne` | Nepali | Tier_3_Niche | 304 | 7 | 0 | $167,000 | 0.00 |
| `gu` | Gujarati | Tier_2_Mid | 282 | 4 | 2 | $178,747 | 6.49 |
| `as` | Assamese | Tier_3_Niche | 205 | 3 | 3 | $500 | 7.12 |
| `xx` | xx | Other_India_CoProd | 58 | 0 | 1 | $0 | 7.40 |
| `de` | de | Other_India_CoProd | 28 | 1 | 2 | $764,947 | 6.55 |
| `sa` | Sanskrit | Tier_3_Niche | 17 | 0 | 0 | $0 | 0.00 |
| `ks` | Kashmiri | Tier_3_Niche | 16 | 0 | 1 | $0 | 5.80 |
| `fr` | fr | Other_India_CoProd | 14 | 0 | 2 | $0 | 5.64 |
| `bo` | bo | Other_India_CoProd | 14 | 0 | 1 | $0 | 7.40 |
| `fa` | fa | Other_India_CoProd | 13 | 1 | 0 | $4,500,000 | 0.00 |
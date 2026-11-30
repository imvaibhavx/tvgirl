import random
from collections import Counter

import pandas as pd

from src.models.aspects import tag_aspects

df = pd.read_csv("data/processed/test.csv")
df["aspects"] = df["text"].apply(tag_aspects)

print("reviews with at least one aspect:", f"{(df['aspects'].str.len() > 0).mean():.0%}")
print("\naspect counts:", Counter(a for tags in df["aspects"] for a in tags).most_common())

# share of negative reviews per aspect
rows = []
for a in ["bugs", "performance", "story", "gameplay", "graphics", "community", "monetization"]:
    sub = df[df["aspects"].apply(lambda t: a in t)]
    if len(sub):
        rows.append((a, len(sub), f"{(~sub['voted_up']).mean():.0%}"))
print("\naspect, n reviews, % thumbs-down:")
for r in rows:
    print(" ", r)

print("\n--- random tagged samples ---")
for _, r in df[df["aspects"].str.len() > 0].sample(8, random_state=1).iterrows():
    print(r["aspects"], "|", r["text"][:110])
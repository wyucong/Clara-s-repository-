from recommend import recommend_recipes   # if you save it as recommend.py

# User inputs
ingredients = ["鸡蛋", "西红柿", "葱"]

results = recommend_recipes(ingredients, min_match=1, limit=5)

for r in results:
    print(r["title"], "→", r["matched_ingredients"])
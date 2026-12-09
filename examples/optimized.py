"""Feature engineering example. Optional inputs = [row_count, multiplier]."""
try:
    size, multiplier = inputs
except NameError:
    size, multiplier = (30000, 3)
values = range(size)
features = [x * multiplier + 1 for x in values if x % 2 == 0]
result = {'count': len(features), 'total': sum(features), 'max': max(features, default=0)}

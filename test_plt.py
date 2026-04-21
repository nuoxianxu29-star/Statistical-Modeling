"""
Simple test visualization
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

print("Starting...")

fig = plt.figure(figsize=(14, 12))
ax = fig.add_subplot(111)

print("Drawing...")

ax.set_title('Simple Test')
ax.plot([1, 2, 3], [1, 2, 3])

print("Saving...")

try:
    fig.savefig('test_simple.png', dpi=50)
    print("Saved successfully!")
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()

print("Done!")

#!/usr/bin/env python
from visualization import visualizer

def main():
    print("Running visualization analysis for TSRF-Transformer model...")
    visualizer.run_all_visualizations()
    print("All visualization analyses completed! Results saved in current directory.")

if __name__ == "__main__":
    main()
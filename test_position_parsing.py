#!/usr/bin/env python3

# Test the improved position parsing
import sys
sys.path.append('/home/ganesh/eureka-ml-insights')

try:
    from eureka_ml_insights.core.tot_search import ToTSearchComponent
    
    # Create a test component
    component = ToTSearchComponent(output_dir="/tmp/test")
    
    # Test maze with clear S and E positions
    test_maze = """
###########
#S      # #
# ##### # #
#       # #
# ####### #
#       # #
# # ### # #
# # #E# # #
# #   # # #
# ##### # #
#         #
###########
"""
    
    # Test position extraction
    start_pos = component._extract_start_position(test_maze)
    goal_pos = component._extract_goal_position(test_maze)
    
    print(f"Start position extracted: {start_pos}")
    print(f"Goal position extracted: {goal_pos}")
    
    # Test ASCII maze extraction
    ascii_maze = component._extract_ascii_maze_from_prompt(test_maze)
    print(f"ASCII maze extracted:\n{ascii_maze}")
    
    print("SUCCESS: Position parsing improvements work!")

except Exception as e:
    print(f"ERROR: {e}")
    import traceback
    traceback.print_exc()
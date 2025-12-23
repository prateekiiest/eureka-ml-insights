# Maze Navigation Prompts 

# 5-shot standard prompt
maze_standard_prompt = '''Navigate through the maze using directional moves (UP, DOWN, LEFT, RIGHT) to reach the goal.
Maze:
```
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
```
Input: Find path from S to E
Answer: DOWN,DOWN,DOWN,DOWN, RIGHT,RIGHT, RIGHT,DOWN,DOWN, DOWN,RIGHT,RIGHT, UP

Maze:
```
#######
#S#   #
# # # #
#   # #
### #E#
#     #
#######
```
Input: Find path from S to E
Answer: DOWN, DOWN, RIGHT, RIGHT, RIGHT, DOWN, RIGHT

Maze:
```
#########
#S      #
# ##### #
#     # #
##### # #
#     #E#
#########
```
Input: Find path from S to E
Answer: RIGHT, RIGHT, RIGHT, RIGHT, RIGHT, RIGHT, DOWN, DOWN, DOWN, DOWN

Maze:
```
#####
#S #
# #E#
#   #
#####
```
Input: Find path from S to E
Answer: DOWN, DOWN, RIGHT, UP

Maze:
```
#######
#S    #
#####E#
#######
```
Input: Find path from S to E
Answer: RIGHT, RIGHT, RIGHT, RIGHT, RIGHT

Input: {input}
'''

# 5-shot Chain of Thought prompt
maze_cot_prompt = '''Navigate through the maze using directional moves (UP, DOWN, LEFT, RIGHT) to reach the goal. Each step, analyze your current position and choose the next valid move.
Maze:
```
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
```
Input: Find path from S to E
Steps:
Start at S (1,1), can go RIGHT or DOWN
Go DOWN to (2,1) (left: RIGHT, DOWN, DOWN, DOWN, DOWN, DOWN, RIGHT, RIGHT, UP, UP)
Go DOWN to (3,1) (left: RIGHT, DOWN, DOWN, DOWN, DOWN, RIGHT, RIGHT, UP, UP)  
Go DOWN to (4,1) (left: RIGHT, DOWN, DOWN, DOWN, RIGHT, RIGHT, UP, UP)
Go DOWN to (5,1) (left: RIGHT, DOWN, DOWN, RIGHT, RIGHT, UP, UP)
Go DOWN to (6,1) (left: RIGHT, DOWN, RIGHT, RIGHT, UP, UP)
Go DOWN to (7,1) (left: RIGHT, RIGHT, RIGHT, UP, UP)
Go RIGHT to (7,2) (left: RIGHT, RIGHT, UP, UP)
Go RIGHT to (7,3) (left: RIGHT, UP, UP)
Go UP to (6,3) (left: UP)
Go UP to (5,3) - reached E
Answer: DOWN, DOWN, DOWN, DOWN, DOWN, DOWN, RIGHT, RIGHT, UP, UP

Maze:
```
#######
#S#   #
# # # #
#   # #
### #E#
#     #
#######
```
Input: Find path from S to E
Steps:
Start at S (1,1), only DOWN available
Go DOWN to (2,1) (left: DOWN, RIGHT, RIGHT, RIGHT, DOWN, RIGHT)
Go DOWN to (3,1) (left: RIGHT, RIGHT, RIGHT, DOWN, RIGHT)
Go RIGHT to (3,2) (left: RIGHT, RIGHT, DOWN, RIGHT)
Go RIGHT to (3,3) (left: RIGHT, DOWN, RIGHT)
Go RIGHT to (3,4) (left: DOWN, RIGHT)  
Go DOWN to (4,4) (left: RIGHT)
Go RIGHT to (4,5) - reached E
Answer: DOWN, DOWN, RIGHT, RIGHT, RIGHT, DOWN, RIGHT

Maze:
```
#########
#S      #
# ##### #
#     # #
##### # #
#     #E#
#########
```  
Input: Find path from S to E
Steps:
Start at S (1,1), can go RIGHT or DOWN
Go RIGHT to (1,2) (left: RIGHT, RIGHT, RIGHT, RIGHT, RIGHT, DOWN, DOWN, DOWN, DOWN)
Go RIGHT to (1,3) (left: RIGHT, RIGHT, RIGHT, RIGHT, DOWN, DOWN, DOWN, DOWN)
Go RIGHT to (1,4) (left: RIGHT, RIGHT, RIGHT, DOWN, DOWN, DOWN, DOWN)
Go RIGHT to (1,5) (left: RIGHT, RIGHT, DOWN, DOWN, DOWN, DOWN)
Go RIGHT to (1,6) (left: RIGHT, DOWN, DOWN, DOWN, DOWN)
Go RIGHT to (1,7) (left: DOWN, DOWN, DOWN, DOWN)
Go DOWN to (2,7) (left: DOWN, DOWN, DOWN)
Go DOWN to (3,7) (left: DOWN, DOWN)
Go DOWN to (4,7) (left: DOWN)
Go DOWN to (5,7) - reached E
Answer: RIGHT, RIGHT, RIGHT, RIGHT, RIGHT, RIGHT, DOWN, DOWN, DOWN, DOWN

Maze:
```
#####
#S #
# #E#
#   #
#####
```
Input: Find path from S to E
Steps:
Start at S (1,1), only DOWN available  
Go DOWN to (2,1) (left: DOWN, RIGHT, UP)
Go DOWN to (3,1) (left: RIGHT, UP)
Go RIGHT to (3,2) (left: UP)
Go UP to (2,2) - reached E
Answer: DOWN, DOWN, RIGHT, UP

Maze:
```
#######
#S    #
#####E#
#######
```
Input: Find path from S to E
Steps:
Start at S (1,1), only RIGHT available
Go RIGHT to (1,2) (left: RIGHT, RIGHT, RIGHT, RIGHT)
Go RIGHT to (1,3) (left: RIGHT, RIGHT, RIGHT)  
Go RIGHT to (1,4) (left: RIGHT, RIGHT)
Go RIGHT to (1,5) (left: RIGHT)
Go RIGHT to (1,6) - reached E
Answer: RIGHT, RIGHT, RIGHT, RIGHT, RIGHT

Input: {input}
'''

# 1-shot propose prompt
maze_propose_prompt = '''Position: (1,1) in maze with walls
Possible next moves:
UP - blocked by wall
DOWN to (2,1) - open space
LEFT - blocked by wall  
RIGHT - blocked by wall
Position: (3,2) in open corridor
Possible next moves:
UP - blocked by wall
DOWN - blocked by wall
LEFT to (3,1) - open space
RIGHT to (3,3) - open space
Position: (2,3) near goal
Possible next moves:
UP to (1,3) - open space
DOWN to (3,3) - open space
LEFT to (2,2) - blocked by wall
RIGHT to (2,4) - open space
Position: {input}
Possible next moves:
'''

# Value prompt - evaluating if current position can reach goal
maze_value_prompt = '''Evaluate if current position can reach goal (sure/likely/impossible)

Maze:
```
#########
#S      #
#  #### #
#     # #
##### # #
#     #E#
#########
```
(1,1) to (1,3)
Path exists: RIGHT, RIGHT
sure
(1,1) to (2,2)
Path exists: DOWN, RIGHT
sure
(2,2) to (3,4)
Path exists: DOWN, RIGHT, RIGHT
sure
(1,1) to (1,5) 
Path exists: RIGHT, RIGHT, RIGHT, RIGHT
sure
(3,3) to (4,5)
Distance reasonable, likely open path
Multiple route options
likely
(1,1) to (4,4)
Partial Path exists, some obstacles expected
Should have alternative routes
likely
(1,1) to (8,8) completely walled off
###
#S#
###
No exit from enclosed area
impossible
(2,2) to (6,6) with walls blocking all paths
All directions blocked by walls
No route possible
impossible
{input}
'''

# Value last step prompt - judging if the complete path is correct
maze_value_last_step_prompt = '''Navigate through maze using directional moves (UP DOWN LEFT RIGHT) to reach goal. Given a maze and solution, judge if correct (sure/impossible).
Maze: S##E (start at (0,0), goal at (0,3))
Solution: RIGHT, RIGHT, RIGHT
Judge:
sure
Maze: S E (start at (0,0), goal at (0,2))
Solution: RIGHT, RIGHT
Judge:
sure
Maze: S-E (start at (0,0), goal at (0,2)) 
Solution: RIGHT, RIGHT
Judge:
sure
Maze: S##E (start at (0,0), goal at (0,3))
Solution: RIGHT, UP, RIGHT, DOWN
Judge:
impossible
Maze: S E (start at (0,0), goal at (0,2))
Solution: RIGHT, DOWN, RIGHT
Judge:
impossible
Maze: S-E (start at (0,0), goal at (0,2))
Solution: LEFT, RIGHT, RIGHT, RIGHT
Judge:
impossible
Maze: {input}
Solution: {answer}
Judge:'''

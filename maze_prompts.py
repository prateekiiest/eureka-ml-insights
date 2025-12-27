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

# Tree of Thought propose prompt - generates candidate next moves
maze_propose_prompt = '''
Maze Navigation - Propose Next Moves

IMPORTANT: All positions are already extracted and provided. Do NOT extract positions from the maze.
Use the provided position information directly.

Given the current state, propose the next possible moves. Consider the maze layout and current position.

Example:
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
PROVIDED Position Info:
- Current Position: (1,1) 
- Goal Position: (5,7)

Possible next moves:
- UP: blocked by wall at (0,1)
- DOWN to (2,1): open space, valid move
- LEFT: blocked by wall at (1,0)  
- RIGHT to (1,2): open space, valid move

Current Position: (3,2), Goal: (5,7)
Possible next moves:
- UP to (2,2): open space, valid move
- DOWN: blocked by wall at (4,2)
- LEFT to (3,1): open space, valid move
- RIGHT to (3,3): open space, valid move

Now for your maze:
{input}

Propose 1-3 possible next moves from the current position, considering walls (#) and open spaces:
Possible next moves:
'''

# Tree of Thought value prompt - evaluates state quality
maze_value_prompt = '''⚠️  CRITICAL INSTRUCTION: POSITIONS ARE PRE-EXTRACTED - DO NOT EXTRACT THEM AGAIN!

Evaluate State Quality - Can Current Position Reach Goal?

🔴 STOP: All positions are already calculated and provided in the input above.
🔴 DO NOT extract or figure out positions from the maze.
🔴 USE ONLY the provided START POSITION, GOAL POSITION, and CURRENT POSITION.

Your task: Analyze if the current position can reach the goal.
Rate as: sure/likely/possible/unlikely/impossible

Examples:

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
PROVIDED Position Info:
- Current Position: (1,1)  
- Goal Position: (5,7)
Analysis: Clear path exists RIGHT then DOWN
Rating: sure

PROVIDED Position Info:
- Current Position: (3,3)
- Goal Position: (5,7) 
Analysis: Multiple routes available, moderate distance
Rating: likely

PROVIDED Position Info:
- Current Position: (1,1)
- Goal Position: (8,8) - completely walled section
```
###
#S#
### 
```
Analysis: No exit from enclosed area, walls block all paths
Rating: impossible

Now evaluate this state:
Rating: likely

Current Position: (1,1), Goal: (8,8) - completely walled section
```
###
#S#
### 
```
Analysis: No exit from enclosed area, walls block all paths
Rating: impossible

Now evaluate this state:
{input}

Consider the current position, goal position, maze layout, and any path taken so far.
Rate the likelihood of reaching the goal from current state:
'''

# Value last step prompt - judging if the complete path is correct
maze_value_last_step_prompt = '''⚠️  CRITICAL: POSITIONS ARE PRE-EXTRACTED - DO NOT EXTRACT THEM AGAIN!

Navigate through maze using directional moves (UP DOWN LEFT RIGHT) to reach goal. Given a maze and solution, judge if correct (sure/impossible).

🔴 USE ONLY the provided position information above - do not extract positions from maze.
Maze: ```S##E``` (start at (0,0), goal at (0,3))
Solution: RIGHT, RIGHT, RIGHT
Judge:
sure
Maze: ```S E``` (start at (0,0), goal at (0,1))
Solution: RIGHT, RIGHT
Judge:
sure
Maze: ```S  E``` (start at (0,0), goal at (0,2)) 
Solution: RIGHT, RIGHT, RIGHT
Judge:
sure
Maze: ```S##E``` (start at (0,0), goal at (0,3))
Solution: RIGHT, UP, RIGHT, DOWN
Judge:
impossible
Maze: ```S E``` (start at (0,0), goal at (0,2))
Solution: RIGHT, DOWN, RIGHT
Judge:
impossible
Maze: ```S  E``` (start at (0,0), goal at (0,2))
Solution: LEFT, RIGHT, RIGHT, RIGHT
Judge:
impossible
Maze: {input}
Solution: {answer}
Judge:'''

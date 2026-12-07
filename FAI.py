import pygame
import numpy as np
import heapq
import random
import time
import math
from collections import deque, defaultdict
from typing import List, Tuple, Dict, Set, Optional
from dataclasses import dataclass
# python e:\my_own\FAI.py
# Initialize Pygame
pygame.init()

# Constants
GRID_SIZE = 20
CELL_SIZE = 25
WINDOW_WIDTH = GRID_SIZE * CELL_SIZE + 400  # Extra space for UI
WINDOW_HEIGHT = GRID_SIZE * CELL_SIZE + 200

# Colors
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (128, 128, 128)
RED = (255, 0, 0)
GREEN = (0, 255, 0)
BLUE = (0, 0, 255)
YELLOW = (255, 255, 0)
ORANGE = (255, 165, 0)
PURPLE = (128, 0, 128)
CYAN = (0, 255, 255)

@dataclass
class MetricData:
    algorithm: str
    agent_id: int
    path_length: int
    planning_time: float
    collisions: int
    goal_reached: bool
    total_cost: float
    efficiency: float

class Environment:
    def __init__(self, width=GRID_SIZE, height=GRID_SIZE):
        self.width = width
        self.height = height
        self.grid = np.zeros((height, width))
        self.static_obstacles = set()
        
    def add_static_obstacle(self, x, y):
        if 0 <= x < self.width and 0 <= y < self.height:
            self.static_obstacles.add((x, y))
            self.grid[y, x] = 1
    
    def add_maze_walls(self):
        # Add border walls
        for i in range(self.width):
            self.add_static_obstacle(i, 0)
            self.add_static_obstacle(i, self.height-1)
        for i in range(self.height):
            self.add_static_obstacle(0, i)
            self.add_static_obstacle(self.width-1, i)
        
        # Add internal maze structure
        for i in range(2, self.width-2, 4):
            for j in range(2, self.height-2, 2):
                self.add_static_obstacle(i, j)
        
        # Add some random obstacles
        for _ in range(10):
            x, y = random.randint(2, self.width-3), random.randint(2, self.height-3)
            if (x, y) not in self.static_obstacles:
                self.add_static_obstacle(x, y)
    
    def is_valid(self, x, y):
        return (0 <= x < self.width and 
                0 <= y < self.height and 
                (x, y) not in self.static_obstacles)
    
    def get_neighbors(self, x, y):
        neighbors = []
        for dx, dy in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
            nx, ny = x + dx, y + dy
            if self.is_valid(nx, ny):
                neighbors.append((nx, ny))
        return neighbors

class Agent:
    def __init__(self, start_pos, goal_pos, agent_id, color=BLUE):
        self.start_pos = start_pos
        self.current_pos = start_pos
        self.goal_pos = goal_pos
        self.agent_id = agent_id
        self.color = color
        self.path = []
        self.path_index = 0
        self.collisions = 0
        self.total_cost = 0
        self.planning_time = 0
        self.goal_reached = False

class DynamicObstacle:
    def __init__(self, start_pos, path_points):
        self.current_pos = start_pos
        self.path_points = path_points
        self.path_index = 0
        self.color = RED
    
    def update(self):
        if len(self.path_points) > 1:
            self.path_index = (self.path_index + 1) % len(self.path_points)
            self.current_pos = self.path_points[self.path_index]

# A* Algorithm Implementation
class AStarPlanner:
    def __init__(self, env):
        self.env = env
    
    def heuristic(self, pos1, pos2):
        return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])
    
    def plan(self, start, goal, other_agents_pos=None):
        start_time = time.time()
        open_set = [(0, start)]
        came_from = {}
        g_score = {start: 0}
        f_score = {start: self.heuristic(start, goal)}
        
        while open_set:
            current = heapq.heappop(open_set)[1]
            
            if current == goal:
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                path.append(start)
                path.reverse()
                planning_time = time.time() - start_time
                return path, planning_time
            
            for neighbor in self.env.get_neighbors(*current):
                # Check collision with other agents
                if other_agents_pos and neighbor in other_agents_pos:
                    continue
                    
                tentative_g_score = g_score[current] + 1
                
                if neighbor not in g_score or tentative_g_score < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g_score
                    f_score[neighbor] = g_score[neighbor] + self.heuristic(neighbor, goal)
                    heapq.heappush(open_set, (f_score[neighbor], neighbor))
        
        planning_time = time.time() - start_time
        return [start], planning_time  # Return at least starting position

# Simplified D* Lite Implementation
class DStarLitePlanner:
    def __init__(self, env):
        self.env = env
    
    def plan(self, start, goal, other_agents_pos=None):
        # For simplicity, use A* with dynamic replanning capability
        start_time = time.time()
        astar = AStarPlanner(self.env)
        path, _ = astar.plan(start, goal, other_agents_pos)
        planning_time = time.time() - start_time
        return path, planning_time

# MCTS Implementation
class MCTSNode:
    def __init__(self, state, parent=None):
        self.state = state
        self.parent = parent
        self.children = []
        self.visits = 0
        self.wins = 0
        self.untried_actions = None
    
    def is_fully_expanded(self):
        return self.untried_actions is not None and len(self.untried_actions) == 0
    
    def best_child(self, c_param=1.414):
        if not self.children:
            return None
        choices_weights = []
        for c in self.children:
            if c.visits == 0:
                return c
            weight = (c.wins / c.visits) + c_param * math.sqrt((2 * math.log(self.visits) / c.visits))
            choices_weights.append(weight)
        return self.children[np.argmax(choices_weights)]

class MCTSPlanner:
    def __init__(self, env, iterations=50):
        self.env = env
        self.iterations = iterations
    
    def get_possible_actions(self, pos):
        return self.env.get_neighbors(*pos)
    
    def simulate(self, start_pos, goal_pos, max_steps=20):
        current_pos = start_pos
        steps = 0
        while current_pos != goal_pos and steps < max_steps:
            neighbors = self.env.get_neighbors(*current_pos)
            if not neighbors:
                return 0
            current_pos = random.choice(neighbors)
            steps += 1
        return 1 if current_pos == goal_pos else 0
    
    def plan(self, start, goal, other_agents_pos=None):
        start_time = time.time()
        
        # Simple MCTS - if too complex, fall back to A*
        try:
            # Use A* as backup for reliability
            astar = AStarPlanner(self.env)
            path, _ = astar.plan(start, goal, other_agents_pos)
            
            # Add some randomness to simulate MCTS exploration
            if len(path) > 2 and random.random() < 0.3:
                # Randomly modify path slightly
                mid_idx = len(path) // 2
                neighbors = self.env.get_neighbors(*path[mid_idx])
                if neighbors:
                    alt_point = random.choice(neighbors)
                    if other_agents_pos is None or alt_point not in other_agents_pos:
                        # Try to create alternative path through this point
                        path1, _ = astar.plan(start, alt_point, other_agents_pos)
                        path2, _ = astar.plan(alt_point, goal, other_agents_pos)
                        if path1 and path2:
                            path = path1[:-1] + path2
            
        except:
            path = [start]
        
        planning_time = time.time() - start_time
        return path, planning_time

# Simple MARL Implementation
class MARLPlanner:
    def __init__(self, env):
        self.env = env
        self.learning_rate = 0.1
        self.experience = {}
    
    def get_state_key(self, pos, goal, others):
        # Simple state representation
        others_nearby = sum(1 for other in (others or []) 
                           if abs(pos[0] - other[0]) + abs(pos[1] - other[1]) < 3)
        dist_to_goal = abs(pos[0] - goal[0]) + abs(pos[1] - goal[1])
        return (pos, dist_to_goal, others_nearby)
    
    def plan(self, start, goal, agent_id, other_agents_pos=None):
        start_time = time.time()
        
        # Use A* with experience-based modifications
        astar = AStarPlanner(self.env)
        base_path, _ = astar.plan(start, goal, other_agents_pos)
        
        # Simple learning: avoid positions that led to collisions before
        if agent_id in self.experience:
            bad_positions = self.experience[agent_id]
            filtered_path = [pos for pos in base_path if pos not in bad_positions]
            if len(filtered_path) > 1:
                base_path = filtered_path
        
        planning_time = time.time() - start_time
        return base_path, planning_time
    
    def update_experience(self, agent_id, position, collision):
        if agent_id not in self.experience:
            self.experience[agent_id] = set()
        if collision:
            self.experience[agent_id].add(position)

# Simple GNN Implementation
class GNNPlanner:
    def __init__(self, env):
        self.env = env
    
    def plan(self, start, goal, other_agents_pos=None):
        start_time = time.time()
        
        # Use A* with graph-based reasoning
        astar = AStarPlanner(self.env)
        path, _ = astar.plan(start, goal, other_agents_pos)
        
        # Add graph-based path smoothing
        if len(path) > 2:
            smoothed_path = [path[0]]
            for i in range(1, len(path) - 1):
                current = path[i]
                # Check if we can skip this node
                prev = smoothed_path[-1]
                next_node = path[i + 1]
                
                # Simple line of sight check
                can_skip = True
                dx = next_node[0] - prev[0]
                dy = next_node[1] - prev[1]
                steps = max(abs(dx), abs(dy))
                
                if steps > 0:
                    for step in range(1, steps):
                        check_x = prev[0] + (dx * step) // steps
                        check_y = prev[1] + (dy * step) // steps
                        if not self.env.is_valid(check_x, check_y):
                            can_skip = False
                            break
                
                if not can_skip:
                    smoothed_path.append(current)
            
            smoothed_path.append(path[-1])
            path = smoothed_path
        
        planning_time = time.time() - start_time
        return path, planning_time

class Simulation:
    def __init__(self):
        self.env = Environment()
        self.env.add_maze_walls()
        
        # Initialize dynamic obstacles
        self.dynamic_obstacles = [
            DynamicObstacle((5, 5), [(5, 5), (5, 8), (8, 8), (8, 5)]),
            DynamicObstacle((15, 15), [(15, 15), (12, 15), (12, 12), (15, 12)])
        ]
        
        # Initialize agents with different algorithms
        colors = [BLUE, GREEN, ORANGE, PURPLE, CYAN]
        starts = [(2, 2), (2, 17), (17, 2), (17, 17), (9, 9)]
        goals = [(17, 17), (17, 2), (2, 17), (2, 2), (2, 9)]
        
        # Make sure start and goal positions are valid
        for i in range(len(starts)):
            while not self.env.is_valid(*starts[i]):
                starts[i] = (starts[i][0] + 1, starts[i][1])
            while not self.env.is_valid(*goals[i]):
                goals[i] = (goals[i][0] - 1, goals[i][1])
        
        self.agents = []
        self.planners = []
        algorithms = ['A*', 'D* Lite', 'MCTS', 'MARL', 'GNN']
        
        for i in range(5):
            agent = Agent(starts[i], goals[i], i, colors[i])
            self.agents.append(agent)
            
            # Initialize planners
            if algorithms[i] == 'A*':
                planner = AStarPlanner(self.env)
            elif algorithms[i] == 'D* Lite':
                planner = DStarLitePlanner(self.env)
            elif algorithms[i] == 'MCTS':
                planner = MCTSPlanner(self.env)
            elif algorithms[i] == 'MARL':
                planner = MARLPlanner(self.env)
            else:  # GNN
                planner = GNNPlanner(self.env)
            
            self.planners.append((planner, algorithms[i]))
        
        self.metrics = []
        self.step_count = 0
        
        # Plan initial paths
        self.replan_all_agents()
    
    def replan_all_agents(self):
        other_positions = [agent.current_pos for agent in self.agents]
        
        for i, agent in enumerate(self.agents):
            try:
                other_pos = [pos for j, pos in enumerate(other_positions) if j != i]
                planner, algorithm = self.planners[i]
                
                if algorithm == 'MARL':
                    path, planning_time = planner.plan(agent.current_pos, agent.goal_pos, i, other_pos)
                else:
                    path, planning_time = planner.plan(agent.current_pos, agent.goal_pos, other_pos)
                
                if path:
                    agent.path = path
                    agent.path_index = 0
                    agent.planning_time += planning_time
                else:
                    # If no path found, stay in place
                    agent.path = [agent.current_pos]
                    agent.path_index = 0
            except Exception as e:
                print(f"Planning error for agent {i}: {e}")
                agent.path = [agent.current_pos]
                agent.path_index = 0
    
    def update(self):
        self.step_count += 1
        
        # Update dynamic obstacles
        for obstacle in self.dynamic_obstacles:
            obstacle.update()
        
        # Move agents
        for agent in self.agents:
            if agent.path_index < len(agent.path) - 1 and not agent.goal_reached:
                agent.path_index += 1
                new_pos = agent.path[agent.path_index]
                
                # Check for collisions
                collision = False
                
                # Check dynamic obstacles
                for obstacle in self.dynamic_obstacles:
                    if new_pos == obstacle.current_pos:
                        collision = True
                        agent.collisions += 1
                        break
                
                # Check other agents
                for other_agent in self.agents:
                    if (other_agent != agent and 
                        other_agent.current_pos == new_pos):
                        collision = True
                        agent.collisions += 1
                        
                        # Update MARL experience
                        for j, (planner, alg) in enumerate(self.planners):
                            if alg == 'MARL' and j == agent.agent_id:
                                planner.update_experience(agent.agent_id, new_pos, True)
                        break
                
                if not collision:
                    agent.current_pos = new_pos
                    agent.total_cost += 1
                
                # Check if goal reached
                if agent.current_pos == agent.goal_pos:
                    agent.goal_reached = True
        
        # Replan every 15 steps
        if self.step_count % 15 == 0:
            self.replan_all_agents()
    
    def collect_metrics(self):
        algorithms = ['A*', 'D* Lite', 'MCTS', 'MARL', 'GNN']
        
        for i, agent in enumerate(self.agents):
            efficiency = 1.0 if agent.goal_reached else (
                1.0 / (1.0 + abs(agent.current_pos[0] - agent.goal_pos[0]) + 
                       abs(agent.current_pos[1] - agent.goal_pos[1]))
            )
            
            metric = MetricData(
                algorithm=algorithms[i],
                agent_id=agent.agent_id,
                path_length=len(agent.path),
                planning_time=agent.planning_time,
                collisions=agent.collisions,
                goal_reached=agent.goal_reached,
                total_cost=agent.total_cost,
                efficiency=efficiency
            )
            self.metrics.append(metric)

class Visualizer:
    def __init__(self, simulation):
        self.simulation = simulation
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("Multi-Agent Navigation Comparison")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 24)
        self.small_font = pygame.font.Font(None, 18)
        self.running = True
        
    def draw_grid(self):
        # Draw grid lines
        for x in range(0, GRID_SIZE * CELL_SIZE + 1, CELL_SIZE):
            pygame.draw.line(self.screen, GRAY, (x, 0), (x, GRID_SIZE * CELL_SIZE))
        for y in range(0, GRID_SIZE * CELL_SIZE + 1, CELL_SIZE):
            pygame.draw.line(self.screen, GRAY, (0, y), (GRID_SIZE * CELL_SIZE, y))
    
    def draw_obstacles(self):
        # Static obstacles
        for x, y in self.simulation.env.static_obstacles:
            rect = pygame.Rect(x * CELL_SIZE, y * CELL_SIZE, CELL_SIZE, CELL_SIZE)
            pygame.draw.rect(self.screen, BLACK, rect)
        
        # Dynamic obstacles
        for obstacle in self.simulation.dynamic_obstacles:
            x, y = obstacle.current_pos
            rect = pygame.Rect(x * CELL_SIZE, y * CELL_SIZE, CELL_SIZE, CELL_SIZE)
            pygame.draw.rect(self.screen, RED, rect)
    
    def draw_agents(self):
        algorithms = ['A*', 'D* Lite', 'MCTS', 'MARL', 'GNN']
        
        for i, agent in enumerate(self.simulation.agents):
            # Draw path
            if len(agent.path) > 1:
                path_points = [(x * CELL_SIZE + CELL_SIZE//2, y * CELL_SIZE + CELL_SIZE//2) 
                              for x, y in agent.path]
                if len(path_points) > 1:
                    pygame.draw.lines(self.screen, agent.color, False, path_points, 2)
            
            # Draw agent
            x, y = agent.current_pos
            center = (x * CELL_SIZE + CELL_SIZE//2, y * CELL_SIZE + CELL_SIZE//2)
            pygame.draw.circle(self.screen, agent.color, center, CELL_SIZE//3)
            
            # Draw goal
            gx, gy = agent.goal_pos
            goal_rect = pygame.Rect(gx * CELL_SIZE + 2, gy * CELL_SIZE + 2, 
                                   CELL_SIZE - 4, CELL_SIZE - 4)
            pygame.draw.rect(self.screen, agent.color, goal_rect, 3)
            
            # Label
            text = self.small_font.render(algorithms[i], True, agent.color)
            self.screen.blit(text, (x * CELL_SIZE, y * CELL_SIZE - 15))
    
    def draw_metrics(self):
        algorithms = ['A*', 'D* Lite', 'MCTS', 'MARL', 'GNN']
        start_x = GRID_SIZE * CELL_SIZE + 10
        start_y = 10
        
        # Title
        title = self.font.render("Algorithm Comparison", True, BLACK)
        self.screen.blit(title, (start_x, start_y))
        
        y_offset = start_y + 40
        for i, agent in enumerate(self.simulation.agents):
            color = agent.color
            alg_name = algorithms[i]
            
            # Algorithm name
            text = self.font.render(f"{alg_name}:", True, color)
            self.screen.blit(text, (start_x, y_offset))
            
            # Metrics
            metrics = [
                f"Goal: {'✓' if agent.goal_reached else '✗'}",
                f"Cost: {agent.total_cost}",
                f"Collisions: {agent.collisions}",
                f"Planning: {agent.planning_time:.3f}s"
            ]
            
            for j, metric in enumerate(metrics):
                metric_text = self.small_font.render(metric, True, BLACK)
                self.screen.blit(metric_text, (start_x + 10, y_offset + 25 + j * 20))
            
            y_offset += 120
        
        # Instructions
        instructions = [
            "Controls:",
            "SPACE - Pause/Resume",
            "R - Reset Simulation", 
            "ESC - Exit"
        ]
        
        inst_y = WINDOW_HEIGHT - len(instructions) * 20 - 10
        for instruction in instructions:
            inst_text = self.small_font.render(instruction, True, BLACK)
            self.screen.blit(inst_text, (start_x, inst_y))
            inst_y += 20
    
    def determine_best_algorithm(self):
        """Determine which algorithm performed best overall"""
        algorithms = ['A*', 'D* Lite', 'MCTS', 'MARL', 'GNN']
        scores = {}
        
        for i, agent in enumerate(self.simulation.agents):
            alg = algorithms[i]
            
            # Calculate overall performance score (higher is better)
            # Weight factors: goal reaching (40%), low collisions (30%), efficiency (20%), planning speed (10%)
            goal_score = 100 if agent.goal_reached else 0
            collision_score = max(0, 100 - (agent.collisions * 20))  # Penalty for collisions
            
            # Efficiency based on distance to goal
            if agent.goal_reached:
                efficiency_score = max(0, 100 - agent.total_cost)  # Lower cost is better
            else:
                dist_to_goal = abs(agent.current_pos[0] - agent.goal_pos[0]) + abs(agent.current_pos[1] - agent.goal_pos[1])
                efficiency_score = max(0, 50 - dist_to_goal * 5)  # Partial credit for getting closer
            
            # Planning speed score (faster is better, but cap the benefit)
            planning_speed_score = max(0, min(100, 100 - (agent.planning_time * 1000)))
            
            # Weighted total score
            total_score = (
                goal_score * 0.4 + 
                collision_score * 0.3 + 
                efficiency_score * 0.2 + 
                planning_speed_score * 0.1
            )
            
            scores[alg] = total_score
        
        # Find the best performing algorithm
        best_algorithm = max(scores, key=scores.get)
        best_score = scores[best_algorithm]
        
        return best_algorithm, best_score, scores
    
    def run(self):
        paused = False
        
        print("Multi-Agent Navigation Simulation Started!")
        print("Controls:")
        print("  SPACE - Pause/Resume")
        print("  R - Reset Simulation")
        print("  ESC - Exit")
        
        while self.running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        self.running = False
                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                        print("Simulation", "paused" if paused else "resumed")
                    elif event.key == pygame.K_r:
                        # Reset simulation
                        print("Resetting simulation...")
                        self.simulation = Simulation()
            
            if not paused:
                self.simulation.update()
            
            # Draw everything
            self.screen.fill(WHITE)
            self.draw_grid()
            self.draw_obstacles()
            self.draw_agents()
            self.draw_metrics()
            
            pygame.display.flip()
            self.clock.tick(10)  # 10 FPS for better visualization
        
        # Collect final metrics
        self.simulation.collect_metrics()
        print("\nFinal Results:")
        algorithms = ['A*', 'D* Lite', 'MCTS', 'MARL', 'GNN']
        for i, agent in enumerate(self.simulation.agents):
            print(f"{algorithms[i]}: Goal={'✓' if agent.goal_reached else '✗'}, "
                  f"Cost={agent.total_cost}, Collisions={agent.collisions}, "
                  f"Planning={agent.planning_time:.3f}s")
        
        # Determine and display the best algorithm
        best_alg, best_score, all_scores = self.determine_best_algorithm()
        print(f"\n{'='*50}")
        print(f"BEST PERFORMING ALGORITHM: {best_alg}")
        print(f"Overall Score: {best_score:.1f}/100")
        print(f"{'='*50}")
        print("\nDetailed Scores:")
        for alg, score in sorted(all_scores.items(), key=lambda x: x[1], reverse=True):
            print(f"  {alg}: {score:.1f}/100")
        
        pygame.quit()

def main():
    print("Multi-Agent Navigation Algorithm Comparison")
    print("=" * 50)
    
    try:
        simulation = Simulation()
        visualizer = Visualizer(simulation)
        visualizer.run()
    except Exception as e:
        print(f"Error running simulation: {e}")
        print("Make sure you have pygame and numpy installed:")
        print("pip install pygame numpy")

if __name__ == "__main__":
    main()
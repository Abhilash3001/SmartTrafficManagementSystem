from __future__ import absolute_import
from __future__ import print_function

import os
import sys
import time
import optparse
import random
import serial
import numpy as np
import torch
import torch.optim as optim
import torch.nn.functional as F
import torch.nn as nn
import matplotlib.pyplot as plt
import json
from datetime import datetime
from collections import deque

# we need to import python modules from the $SUMO_HOME/tools directory
if "SUMO_HOME" in os.environ:
    tools = os.path.join(os.environ["SUMO_HOME"], "tools")
    sys.path.append(tools)
else:
    sys.exit("please declare environment variable 'SUMO_HOME'")

from sumolib import checkBinary
import traci

# ============ UTILITY FUNCTIONS ============

def get_vehicle_numbers(lanes):
    """Get number of vehicles per lane"""
    vehicle_per_lane = dict()
    for l in lanes:
        vehicle_per_lane[l] = 0
        for k in traci.lane.getLastStepVehicleIDs(l):
            try:
                if traci.vehicle.getLanePosition(k) > 10:
                    vehicle_per_lane[l] += 1
            except Exception:
                # ignore vehicles that disappear between calls
                continue
    return vehicle_per_lane


def get_waiting_time(lanes):
    """Calculate total waiting time across lanes"""
    waiting_time = 0
    for lane in lanes:
        try:
            waiting_time += traci.lane.getWaitingTime(lane)
        except Exception:
            continue
    return waiting_time


def is_emergency_vehicle(vehicle_id):
    """Check if vehicle is emergency (ambulance, fire truck, police)
    Fallback: if type info not available, check id prefix like 'emg' or 'ambulance'."""
    try:
        vtype = traci.vehicle.getTypeID(vehicle_id)
        return vtype in ['emergency', 'ambulance', 'firetruck', 'police']
    except Exception:
        # fallback by id prefix
        return str(vehicle_id).lower().startswith(('emg', 'ambul', 'ambulance', 'pol'))


def get_emergency_vehicles(lanes):
    """Get count and lanes of emergency vehicles"""
    emergency_count = {lane: 0 for lane in lanes}
    for lane in lanes:
        for vid in traci.lane.getLastStepVehicleIDs(lane):
            if is_emergency_vehicle(vid):
                emergency_count[lane] += 1
    return emergency_count


def phaseDuration(junction, phase_time, phase_state):
    """Set traffic light phase"""
    try:
        traci.trafficlight.setRedYellowGreenState(junction, phase_state)
        traci.trafficlight.setPhaseDuration(junction, phase_time)
    except Exception:
        # As a fallback, try setting phase by index if strings fail
        try:
            # if phase_state is an int, setPhase
            if isinstance(phase_state, int):
                traci.trafficlight.setPhase(junction, phase_state)
                traci.trafficlight.setPhaseDuration(junction, phase_time)
        except Exception:
            pass


# ============ PRIORITIZED EXPERIENCE REPLAY ============

class PrioritizedReplayBuffer:
    """Prioritized Experience Replay Buffer"""
    def __init__(self, max_size, input_dims, alpha=0.6):
        self.max_size = max_size
        self.alpha = alpha  # How much prioritization to use
        self.ptr = 0
        self.size = 0

        self.state_memory = np.zeros((max_size, input_dims), dtype=np.float32)
        self.new_state_memory = np.zeros((max_size, input_dims), dtype=np.float32)
        self.action_memory = np.zeros(max_size, dtype=np.int32)
        self.reward_memory = np.zeros(max_size, dtype=np.float32)
        self.terminal_memory = np.zeros(max_size, dtype=np.bool_)
        self.priorities = np.zeros(max_size, dtype=np.float32)

    def store(self, state, action, reward, next_state, done):
        """Store transition with max priority"""
        max_priority = self.priorities.max() if self.size > 0 else 1.0

        self.state_memory[self.ptr] = state
        self.action_memory[self.ptr] = action
        self.reward_memory[self.ptr] = reward
        self.new_state_memory[self.ptr] = next_state
        self.terminal_memory[self.ptr] = done
        self.priorities[self.ptr] = max_priority

        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size, beta=0.4):
        """Sample batch with priorities"""
        if self.size == 0:
            return None

        # Calculate sampling probabilities
        priorities = self.priorities[:self.size]
        probs = priorities ** self.alpha
        probs /= probs.sum()

        # Sample indices
        indices = np.random.choice(self.size, min(batch_size, self.size), p=probs, replace=False)

        # Calculate importance sampling weights
        weights = (self.size * probs[indices]) ** (-beta)
        weights /= weights.max()

        return (
            self.state_memory[indices],
            self.action_memory[indices],
            self.reward_memory[indices],
            self.new_state_memory[indices],
            self.terminal_memory[indices],
            indices,
            weights
        )

    def update_priorities(self, indices, priorities):
        """Update priorities based on TD error"""
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority + 1e-6  # Small constant to avoid zero priority


# ============ DOUBLE DQN MODEL ============

class Model(nn.Module):
    """Neural Network for Q-Learning"""
    def __init__(self, lr, input_dims, fc1_dims, fc2_dims, n_actions):
        super(Model, self).__init__()
        self.lr = lr
        self.input_dims = input_dims
        self.fc1_dims = fc1_dims
        self.fc2_dims = fc2_dims
        self.n_actions = n_actions

        self.linear1 = nn.Linear(self.input_dims, self.fc1_dims)
        self.linear2 = nn.Linear(self.fc1_dims, self.fc2_dims)
        self.linear3 = nn.Linear(self.fc2_dims, self.n_actions)

        self.optimizer = optim.Adam(self.parameters(), lr=self.lr)
        self.loss = nn.MSELoss()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(self.device)

    def forward(self, state):
        x = F.relu(self.linear1(state))
        x = F.relu(self.linear2(x))
        actions = self.linear3(x)
        return actions


# ============ ENHANCED AGENT WITH DOUBLE DQN ============

class EnhancedAgent:
    """Enhanced Agent with Double DQN and Prioritized Replay"""
    def __init__(
        self,
        gamma,
        epsilon,
        lr,
        input_dims,
        fc1_dims,
        fc2_dims,
        batch_size,
        n_actions,
        junctions,
        max_memory_size=100000,
        epsilon_dec=5e-4,
        epsilon_end=0.05,
    ):
        self.gamma = gamma
        self.epsilon = epsilon
        self.lr = lr
        self.batch_size = batch_size
        self.input_dims = input_dims
        self.n_actions = n_actions
        self.action_space = [i for i in range(n_actions)]
        self.junctions = junctions
        self.epsilon_dec = epsilon_dec
        self.epsilon_end = epsilon_end
        self.iter_cntr = 0
        self.replace_target = 100

        # Double DQN: Policy network and Target network
        self.Q_eval = Model(lr, input_dims, fc1_dims, fc2_dims, n_actions)
        self.Q_target = Model(lr, input_dims, fc1_dims, fc2_dims, n_actions)
        self.Q_target.load_state_dict(self.Q_eval.state_dict())
        self.Q_target.eval()

        # Prioritized replay buffer for each junction
        self.memory = {
            junction: PrioritizedReplayBuffer(max_memory_size, input_dims)
            for junction in junctions
        }

        # Beta for importance sampling (annealed from 0.4 to 1.0)
        self.beta = 0.4
        self.beta_increment = 0.001

    def store_transition(self, state, action, reward, state_, done, junction):
        """Store transition in prioritized replay buffer"""
        self.memory[junction].store(state, action, reward, state_, done)

    def choose_action(self, observation, emergency_bonus=None):
        """Choose action with epsilon-greedy policy and emergency priority"""
        state = torch.tensor([observation], dtype=torch.float).to(self.Q_eval.device)

        if np.random.random() > self.epsilon:
            with torch.no_grad():
                actions = self.Q_eval.forward(state)
            action = torch.argmax(actions).item()
        else:
            action = np.random.choice(self.action_space)

        # emergency_bonus, if provided, should be an action index to force
        if emergency_bonus is not None:
            try:
                a = int(emergency_bonus)
                if 0 <= a < self.n_actions:
                    action = a
            except Exception:
                pass

        return int(action)

    def learn(self, junction):
        """Learn using Double DQN with Prioritized Experience Replay"""
        if self.memory[junction].size < self.batch_size:
            return

        self.Q_eval.optimizer.zero_grad()

        # Sample from prioritized replay buffer
        batch = self.memory[junction].sample(self.batch_size, self.beta)
        if batch is None:
            return

        state_batch, action_batch, reward_batch, new_state_batch, terminal_batch, indices, weights = batch

        state_batch = torch.tensor(state_batch).to(self.Q_eval.device)
        new_state_batch = torch.tensor(new_state_batch).to(self.Q_eval.device)
        reward_batch = torch.tensor(reward_batch).to(self.Q_eval.device)
        terminal_batch = torch.tensor(terminal_batch).to(self.Q_eval.device)
        weights = torch.tensor(weights).to(self.Q_eval.device)

        # Double DQN: Use Q_eval to select actions, Q_target to evaluate
        q_eval = self.Q_eval.forward(state_batch)
        q_next_eval = self.Q_eval.forward(new_state_batch)
        q_next_target = self.Q_target.forward(new_state_batch)

        q_pred = q_eval[range(len(action_batch)), action_batch]

        # Select best action using eval network
        best_actions = torch.argmax(q_next_eval, dim=1)
        q_next_target[terminal_batch] = 0.0

        # Evaluate using target network
        q_target = reward_batch + self.gamma * q_next_target[range(len(best_actions)), best_actions]

        # Calculate TD error for priority update
        td_errors = torch.abs(q_target - q_pred).detach().cpu().numpy()
        self.memory[junction].update_priorities(indices, td_errors)

        # Weighted loss
        loss = (weights * (q_target - q_pred) ** 2).mean()

        loss.backward()
        self.Q_eval.optimizer.step()

        # Update target network periodically
        if self.iter_cntr % self.replace_target == 0:
            self.Q_target.load_state_dict(self.Q_eval.state_dict())

        self.iter_cntr += 1
        self.epsilon = max(self.epsilon - self.epsilon_dec, self.epsilon_end)
        self.beta = min(self.beta + self.beta_increment, 1.0)

    def save(self, model_name):
        """Save both networks"""
        os.makedirs('models', exist_ok=True)
        torch.save({
            'Q_eval': self.Q_eval.state_dict(),
            'Q_target': self.Q_target.state_dict(),
        }, f'models/{model_name}.bin')

    def load(self, model_name):
        """Load both networks"""
        checkpoint = torch.load(f'models/{model_name}.bin', map_location=self.Q_eval.device)
        self.Q_eval.load_state_dict(checkpoint['Q_eval'])
        self.Q_target.load_state_dict(checkpoint['Q_target'])


# ============ METRICS TRACKER ============

class MetricsTracker:
    """Track and save training metrics"""
    def __init__(self, model_name):
        self.model_name = model_name
        self.metrics = {
            'epochs': [],
            'total_waiting_time': [],
            'avg_waiting_time': [],
            'emergency_vehicles_passed': [],
            'actions_taken': [],
            'epsilon': [],
            'timestamp': []
        }

    def add_epoch(self, epoch, total_time, avg_time, emergency_count, actions, epsilon):
        """Add epoch metrics"""
        self.metrics['epochs'].append(epoch)
        self.metrics['total_waiting_time'].append(float(total_time))
        self.metrics['avg_waiting_time'].append(float(avg_time))
        self.metrics['emergency_vehicles_passed'].append(int(emergency_count))
        self.metrics['actions_taken'].append(actions)
        self.metrics['epsilon'].append(float(epsilon))
        self.metrics['timestamp'].append(datetime.now().isoformat())

    def save(self):
        """Save metrics to JSON"""
        os.makedirs('metrics', exist_ok=True)
        with open(f'metrics/{self.model_name}_metrics.json', 'w') as f:
            json.dump(self.metrics, f, indent=2)

    def plot_metrics(self):
        """Generate comprehensive plots"""
        os.makedirs('plots', exist_ok=True)

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'Training Metrics - {self.model_name}', fontsize=16)

        # Total waiting time
        axes[0, 0].plot(self.metrics['epochs'], self.metrics['total_waiting_time'])
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Total Waiting Time')
        axes[0, 0].set_title('Total Waiting Time vs Epoch')
        axes[0, 0].grid(True)

        # Average waiting time
        axes[0, 1].plot(self.metrics['epochs'], self.metrics['avg_waiting_time'])
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Average Waiting Time')
        axes[0, 1].set_title('Average Waiting Time vs Epoch')
        axes[0, 1].grid(True)

        # Emergency vehicles
        axes[1, 0].plot(self.metrics['epochs'], self.metrics['emergency_vehicles_passed'])
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Emergency Vehicles Passed')
        axes[1, 0].set_title('Emergency Vehicles Handled')
        axes[1, 0].grid(True)

        # Epsilon decay
        axes[1, 1].plot(self.metrics['epochs'], self.metrics['epsilon'])
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Epsilon')
        axes[1, 1].set_title('Exploration Rate (Epsilon) Decay')
        axes[1, 1].grid(True)

        plt.tight_layout()
        plt.savefig(f'plots/{self.model_name}_comprehensive_metrics.png', dpi=300)
        plt.show()


# ============ MAIN TRAINING LOOP ============

def build_phase_patterns(num_lanes, n_actions=4):
    """Build generic phase strings for arbitrary lane counts.
    Strategy: each action gives green to one contiguous group (approx) of lanes.
    Returns list of phase strings length=num_lanes (G or r) for each action.
    """
    patterns = []
    group_size = max(1, num_lanes // 2)
    for a in range(n_actions):
        state = ['r'] * num_lanes
        # pick a start for this action
        start = (a * group_size) % num_lanes
        for i in range(group_size):
            state[(start + i) % num_lanes] = 'G'
        patterns.append(''.join(state))
    return patterns


def run(train=True, model_name="model", epochs=50, steps=500, ard=False, sumocfg=None):
    """Execute the enhanced training loop"""

    # Decide which sumocfg to use
    if sumocfg is None:
        # prefer user-provided configuration.sumocfg
        if os.path.exists('configuration.sumocfg'):
            sumocfg = 'configuration.sumocfg'
        elif os.path.exists('complex.sumocfg'):
            sumocfg = 'complex.sumocfg'
        else:
            sys.exit("No sumocfg file found. Provide --sumocfg <path> or place configuration.sumocfg in the folder.")

    # Arduino setup (if needed)
    if ard:
        arduino = serial.Serial(port='COM4', baudrate=9600, timeout=.1)
        def write_read(x):
            arduino.write(bytes(x, 'utf-8'))
            time.sleep(0.05)
            return arduino.readline()

    # Initialize metrics tracker
    tracker = MetricsTracker(model_name)

    best_time = np.inf

    # Start initial SUMO session to get junction info
    traci.start([checkBinary("sumo"), "-c", sumocfg, "--tripinfo-output", "maps/tripinfo.xml"])
    all_junctions = traci.trafficlight.getIDList()
    if len(all_junctions) == 0:
        traci.close()
        sys.exit("No traffic lights found in the SUMO network — check your .net.xml and .sumocfg files.")

    junction_numbers = list(range(len(all_junctions)))

    # Figure out input_dims based on the first junction
    controlled_lanes = traci.trafficlight.getControlledLanes(all_junctions[0])
    num_lanes = len(controlled_lanes)

    traci.close()

    # Prepare generic phase patterns (strings of length num_lanes)
    phase_patterns = build_phase_patterns(num_lanes, n_actions=4)

    # Initialize enhanced agent with dynamic input dimensions
    brain = EnhancedAgent(
        gamma=0.99,
        epsilon=1.0 if train else 0.0,  # Start with full exploration
        lr=0.001,
        input_dims=num_lanes, # Dynamically set based on map
        fc1_dims=256,
        fc2_dims=256,
        batch_size=64,
        n_actions=4,
        junctions=junction_numbers,
    )

    if not train:
        brain.load(model_name)

    print(f"Device: {brain.Q_eval.device}")
    print(f"Training: {train}")
    print(f"Junctions: {len(all_junctions)}")
    print(f"Input Dimensions (lanes controlled by junction 0): {num_lanes}")

    # Training loop
    for e in range(epochs):
        if train:
            traci.start([checkBinary("sumo"), "-c", sumocfg, "--tripinfo-output", "tripinfo.xml"])
        else:
            traci.start([checkBinary("sumo-gui"), "-c", sumocfg, "--tripinfo-output", "tripinfo.xml"])

        print(f"\n{'='*50}")
        print(f"Epoch: {e+1}/{epochs} | Epsilon: {brain.epsilon:.3f}")
        print(f"{'='*50}")

        # Patterns are per-action simple G/r strings; we'll use same for all junctions
        select_lane = [[pat] for pat in phase_patterns]

        # Initialize tracking variables
        step = 0
        total_time = 0
        total_steps = 0
        emergency_vehicle_count = 0
        actions_per_junction = {j: [] for j in junction_numbers}

        traffic_lights_time = dict()
        prev_wait_time = dict()
        prev_vehicles_per_lane = dict()
        prev_action = dict()

        for junction_number, junction in enumerate(all_junctions):
            prev_wait_time[junction] = 0
            prev_action[junction_number] = 0
            traffic_lights_time[junction] = 0
            prev_vehicles_per_lane[junction_number] = [0] * num_lanes

        # Simulation loop
        while step <= steps:
            traci.simulationStep()

            for junction_number, junction in enumerate(all_junctions):
                controlled = traci.trafficlight.getControlledLanes(junction)
                waiting_time = get_waiting_time(controlled)
                total_time += waiting_time
                total_steps += 1

                if traffic_lights_time[junction] == 0:
                    vehicles_per_lane = get_vehicle_numbers(controlled)

                    reward = -1 * waiting_time
                    state_ = list(vehicles_per_lane.values())
                    state = prev_vehicles_per_lane[junction_number]
                    prev_vehicles_per_lane[junction_number] = state_

                    # store transition; pad/truncate state to input_dims if needed
                    s = np.array(state, dtype=np.float32)
                    s_ = np.array(state_, dtype=np.float32)
                    if len(s) != brain.input_dims:
                        s = np.resize(s, brain.input_dims)
                    if len(s_) != brain.input_dims:
                        s_ = np.resize(s_, brain.input_dims)

                    brain.store_transition(s, prev_action[junction_number], reward, s_, (step==steps), junction_number)

                    # emergency handling
                    emergency_counts = get_emergency_vehicles(controlled)
                    emergency_lane = None
                    for idx, lane in enumerate(controlled):
                        if emergency_counts.get(lane, 0) > 0:
                            # map lane index to an action index heuristically
                            emergency_lane = (idx * len(phase_patterns)) // max(1, len(controlled))
                            break

                    lane_action = brain.choose_action(s_, emergency_bonus=emergency_lane)
                    prev_action[junction_number] = lane_action
                    actions_per_junction[junction_number].append(lane_action)

                    # Set phase using generated pattern
                    phase_state = phase_patterns[lane_action]
                    # If SUMO expects longer strings (like pairs), repeat the pattern or use it directly
                    try:
                        phaseDuration(junction, 6, phase_state)
                    except Exception:
                        # fallback: try integer phase index
                        try:
                            phaseDuration(junction, 6, lane_action)
                        except Exception:
                            pass

                    traffic_lights_time[junction] = 6

                    if ard:
                        ph = str(traci.trafficlight.getPhase(junction))
                        write_read(ph)

                    # Learn
                    if train:
                        brain.learn(junction_number)
                else:
                    traffic_lights_time[junction] -= 1

            step += 1

        # Calculate metrics
        avg_time = total_time / total_steps if total_steps > 0 else 0

        print(f"Total Waiting Time: {total_time:.2f}")
        print(f"Average Waiting Time: {avg_time:.2f}")

        # Count emergency vehicles handled (quick heuristic)
        emergency_vehicle_count = sum([sum(get_emergency_vehicles(traci.trafficlight.getControlledLanes(j)).values()) for j in all_junctions])

        # Track metrics
        tracker.add_epoch(e, total_time, avg_time, emergency_vehicle_count,
                         actions_per_junction, brain.epsilon)

        # Save best model
        if total_time < best_time:
            best_time = total_time
            if train:
                brain.save(model_name)
                print(f"✓ New best model saved! (Time: {total_time:.2f})")

        traci.close()
        sys.stdout.flush()

        if not train:
            break

    # Save metrics and generate plots
    if train:
        tracker.save()
        tracker.plot_metrics()
        print(f"\n{'='*50}")
        print(f"Training Complete!")
        print(f"Best Time: {best_time:.2f}")
        print(f"Metrics saved to: metrics/{model_name}_metrics.json")
        print(f"Plots saved to: plots/{model_name}_comprehensive_metrics.png")
        print(f"{'='*50}")


def get_options():
    """Parse command line options"""
    optParser = optparse.OptionParser()
    optParser.add_option("-m", dest='model_name', type='string', 
                        default="model_enhanced", help="name of model")
    optParser.add_option("--train", action='store_true', default=False, 
                        help="training or testing")
    optParser.add_option("-e", dest='epochs', type='int', default=50, 
                        help="Number of epochs")
    optParser.add_option("-s", dest='steps', type='int', default=500, 
                        help="Number of steps")
    optParser.add_option("--ard", action='store_true', default=False, 
                        help="Connect Arduino")
    optParser.add_option("--sumocfg", dest='sumocfg', type='string', default=None,
                        help="Path to SUMO configuration file (.sumocfg)")
    options, args = optParser.parse_args()
    return options


if __name__ == "__main__":
    options = get_options()
    run(train=options.train, model_name=options.model_name, 
        epochs=options.epochs, steps=options.steps, ard=options.ard, sumocfg=options.sumocfg)

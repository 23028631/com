"""
================================================================================
Physics-Informed Neural Network (PINN) Implementation for Viscous Burgers' Equation
================================================================================
This code solves: u_t + u*u_x = nu*u_xx + g(x,t)
Domain: [-pi, pi] x (0, T]
Initial condition: u(x,0) = sin(x)
Boundary conditions: u(-pi,t) = u(pi,t) = 0
Exact solution: u(x,t) = exp(-nu*t)*sin(x)
Source term: g(x,t) = 0.5*exp(-2*nu*t)*sin(2x)

Method: Physics-Informed Neural Network (PINN) with sinusoidal activation
Features: Mesh-free, continuous solution, automatic differentiation
Reference: Raissi et al. (2017)
================================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers
from sklearn.preprocessing import StandardScaler
import time
from scipy.stats import qmc

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Enable eager execution for debugging
tf.config.run_functions_eagerly(True)


# ============================================================================
# CONFIGURATION PARAMETERS
# ============================================================================
class Config:
    """Configuration parameters for PINN"""
    # Physical parameters
    nu = 0.01                          # Viscosity coefficient
    T = 1.0                            # Final time
    a = -np.pi                         # Left boundary
    b = np.pi                          # Right boundary
    
    # Domain bounds for normalization
    x_min, x_max = -np.pi, np.pi
    t_min, t_max = 0.0, T
    
    # Neural network architecture
    input_dim = 2                      # (x, t)
    hidden_layers = 5                  # Number of hidden layers
    neurons_per_layer = 80             # Neurons in each hidden layer
    output_dim = 1                     # u(x,t)
    activation = 'sin'                 # Activation function: 'sin' or 'tanh'
    
    # Training parameters
    n_colloc = 5000                    # Number of collocation points (PDE) - reduced for speed
    n_ic = 500                         # Number of initial condition points
    n_bc = 500                         # Number of boundary condition points
    
    n_epochs = 3000                    # Training epochs - reduced for speed
    batch_size = 128
    learning_rate = 0.001
    
    # Loss weights (unweighted strategy for stable training)
    weight_pde = 1.0
    weight_ic = 1.0
    weight_bc = 1.0
    
    # Validation parameters
    n_test = 100                       # Test points per dimension
    

# ============================================================================
# CUSTOM LAYERS AND ACTIVATIONS
# ============================================================================
class SinActivation(layers.Layer):
    """Custom sinusoidal activation function layer"""
    def call(self, x):
        return tf.sin(x)


def create_activation(activation_name):
    """Create activation function based on name"""
    if activation_name == 'sin':
        return SinActivation()
    elif activation_name == 'tanh':
        return layers.Activation('tanh')
    else:
        return layers.Activation('relu')


# ============================================================================
# PINN MODEL CLASS
# ============================================================================
class BurgersPINN:
    """Physics-Informed Neural Network for Viscous Burgers' Equation"""
    
    def __init__(self, config):
        """Initialize PINN model"""
        self.config = config
        self.history = {'loss': [], 'loss_pde': [], 'loss_ic': [], 'loss_bc': []}
        
        # Build neural network
        self.model = self._build_model()
        
        # Input normalizers
        self.scaler_x = StandardScaler()
        self.scaler_t = StandardScaler()
        
        print("=" * 70)
        print("PHYSICS-INFORMED NEURAL NETWORK (PINN) FOR BURGERS EQUATION")
        print("=" * 70)
        print(f"\nNetwork Architecture:")
        print(f"  Input Layer:     {config.input_dim} neurons (x, t)")
        print(f"  Hidden Layers:   {config.hidden_layers} layers × {config.neurons_per_layer} neurons")
        print(f"  Activation:      {config.activation}")
        print(f"  Output Layer:    {config.output_dim} neuron (u)")
        print(f"\nTraining Configuration:")
        print(f"  Collocation points (PDE):     {config.n_colloc}")
        print(f"  Initial condition points:     {config.n_ic}")
        print(f"  Boundary condition points:    {config.n_bc}")
        print(f"  Total training points:        {config.n_colloc + config.n_ic + config.n_bc}")
        print(f"  Epochs:                       {config.n_epochs}")
        print(f"  Batch size:                   {config.batch_size}")
        print(f"  Learning rate:                {config.learning_rate}")
        print("\n" + "=" * 70)
    
    def _build_model(self):
        """Build feedforward neural network with custom activation"""
        config = self.config
        
        model = models.Sequential()
        
        # Input layer
        model.add(layers.Input(shape=(config.input_dim,)))
        
        # Hidden layers with custom activation
        for _ in range(config.hidden_layers):
            model.add(layers.Dense(config.neurons_per_layer, 
                                   kernel_initializer='glorot_normal',
                                   bias_initializer='zeros'))
            model.add(create_activation(config.activation))
        
        # Output layer
        model.add(layers.Dense(config.output_dim, 
                              kernel_initializer='glorot_normal',
                              bias_initializer='zeros'))
        
        return model
    
    def _generate_training_data(self):
        """Generate training data using Latin Hypercube Sampling (LHS)"""
        config = self.config
        
        print("\nGenerating Training Data...")
        
        # Collocation points (interior PDE points) - Latin Hypercube Sampling
        sampler = qmc.LatinHypercube(d=2, seed=42)
        lhs_samples = sampler.random(n=config.n_colloc)
        
        x_colloc = (config.a + lhs_samples[:, 0] * (config.b - config.a)).astype(np.float32)
        t_colloc = (config.t_min + lhs_samples[:, 1] * (config.T - config.t_min)).astype(np.float32)
        
        # Initial condition points: u(x, 0) = sin(x)
        x_ic = np.linspace(config.a, config.b, config.n_ic).astype(np.float32)
        t_ic = np.zeros(config.n_ic, dtype=np.float32)
        u_ic = np.sin(x_ic).astype(np.float32)
        
        # Boundary condition points: u(-pi, t) = u(pi, t) = 0
        t_bc = np.linspace(config.t_min, config.T, config.n_bc).astype(np.float32)
        x_bc_left = np.full(config.n_bc, config.a, dtype=np.float32)
        x_bc_right = np.full(config.n_bc, config.b, dtype=np.float32)
        u_bc = np.zeros(config.n_bc, dtype=np.float32)
        
        print(f"  ✓ Collocation points (PDE):      {config.n_colloc}")
        print(f"  ✓ Initial condition points:      {config.n_ic}")
        print(f"  ✓ Boundary condition points:     {config.n_bc} × 2 (left & right)")
        
        return {
            'colloc': (x_colloc, t_colloc),
            'ic': (x_ic, t_ic, u_ic),
            'bc_left': (x_bc_left, t_bc, u_bc),
            'bc_right': (x_bc_right, t_bc, u_bc)
        }
    
    def _normalize_input(self, x, t):
        """Normalize spatial and temporal coordinates"""
        # Ensure float32 precision
        x = tf.cast(x, tf.float32)
        t = tf.cast(t, tf.float32)
        
        # Fit normalizers on domain bounds
        x_norm = (x - self.config.x_min) / (self.config.x_max - self.config.x_min) * 2 - 1
        t_norm = (t - self.config.t_min) / (self.config.t_max - self.config.t_min) * 2 - 1
        return x_norm, t_norm
    
    def _exact_solution(self, x, t):
        """Compute exact solution"""
        return np.exp(-self.config.nu * t) * np.sin(x)
    
    def _source_term(self, x, t):
        """Source term g(x,t) = 0.5 * exp(-2*nu*t) * sin(2x)"""
        return 0.5 * np.exp(-2 * self.config.nu * t) * np.sin(2 * x)
    
    def _compute_residuals(self, x, t):
        """Compute PDE residual using automatic differentiation"""
        # Convert to float32 and create variables
        x = tf.Variable(tf.cast(x, tf.float32), dtype=tf.float32)
        t = tf.Variable(tf.cast(t, tf.float32), dtype=tf.float32)
        
        with tf.GradientTape(persistent=True) as tape:
            tape.watch(x)
            tape.watch(t)
            
            # Forward pass
            u = self.model(tf.stack([x, t], axis=1))
            
            # First derivatives
            u_t = tape.gradient(u, t)
            u_x = tape.gradient(u, x)
        
        # Second derivative - compute outside the tape context
        with tf.GradientTape() as tape2:
            tape2.watch(x)
            u_x_temp = self.model(tf.stack([x, t], axis=1))
            u_x_temp = tape2.gradient(u_x_temp, x)
        
        u_xx = tape2.gradient(u_x_temp, x)
        
        # Source term - convert tensors to numpy only outside graph mode
        g_x = x.numpy().astype(np.float32) if hasattr(x, 'numpy') else x
        g_t = t.numpy().astype(np.float32) if hasattr(t, 'numpy') else t
        g = self._source_term(g_x, g_t)
        g = tf.cast(g, tf.float32)
        
        # Residual: u_t + u*u_x - nu*u_xx - g
        residual = u_t + u * u_x - self.config.nu * u_xx - g
        
        return residual
    
    def _loss_pde(self, x_colloc, t_colloc):
        """Physics loss (PDE residual)"""
        residual = self._compute_residuals(x_colloc, t_colloc)
        return tf.reduce_mean(tf.square(residual))
    
    def _loss_ic(self, x_ic, t_ic, u_ic):
        """Initial condition loss"""
        x_ic = tf.cast(x_ic, tf.float32)
        t_ic = tf.cast(t_ic, tf.float32)
        u_ic = tf.cast(u_ic, tf.float32)
        
        x_norm, t_norm = self._normalize_input(x_ic, t_ic)
        u_pred = self.model(tf.stack([x_norm, t_norm], axis=1))
        return tf.reduce_mean(tf.square(u_pred - u_ic))
    
    def _loss_bc(self, x_bc, t_bc):
        """Boundary condition loss (homogeneous Dirichlet)"""
        x_bc = tf.cast(x_bc, tf.float32)
        t_bc = tf.cast(t_bc, tf.float32)
        
        x_norm, t_norm = self._normalize_input(x_bc, t_bc)
        u_pred = self.model(tf.stack([x_norm, t_norm], axis=1))
        return tf.reduce_mean(tf.square(u_pred))
    
    def train(self):
        """Train the PINN model"""
        config = self.config
        
        # Generate training data
        train_data = self._generate_training_data()
        
        # Optimizer
        optimizer = optimizers.Adam(learning_rate=config.learning_rate)
        
        print("\nStarting Training...")
        print("Epoch │ Total Loss   │ PDE Loss    │ IC Loss     │ BC Loss")
        print("─" * 65)
        
        start_time = time.time()
        
        for epoch in range(config.n_epochs):
            with tf.GradientTape() as tape:
                # Extract training data
                x_colloc, t_colloc = train_data['colloc']
                x_ic, t_ic, u_ic = train_data['ic']
                x_bc_l, t_bc, u_bc_l = train_data['bc_left']
                x_bc_r, t_bc_r, u_bc_r = train_data['bc_right']
                
                # Compute losses
                loss_pde = self._loss_pde(x_colloc, t_colloc)
                loss_ic = self._loss_ic(x_ic, t_ic, u_ic)
                loss_bc_l = self._loss_bc(x_bc_l, t_bc)
                loss_bc_r = self._loss_bc(x_bc_r, t_bc_r)
                loss_bc = (loss_bc_l + loss_bc_r) / 2
                
                # Total loss (unweighted)
                total_loss = (config.weight_pde * loss_pde + 
                             config.weight_ic * loss_ic + 
                             config.weight_bc * loss_bc)
            
            # Backpropagation
            trainable_vars = self.model.trainable_variables
            gradients = tape.gradient(total_loss, trainable_vars)
            optimizer.apply_gradients(zip(gradients, trainable_vars))
            
            # Store history
            self.history['loss'].append(float(total_loss))
            self.history['loss_pde'].append(float(loss_pde))
            self.history['loss_ic'].append(float(loss_ic))
            self.history['loss_bc'].append(float(loss_bc))
            
            # Print progress
            if (epoch + 1) % 300 == 0 or epoch == 0:
                print(f"{epoch+1:5d} │ {total_loss:.6e} │ {loss_pde:.6e} │ "
                      f"{loss_ic:.6e} │ {loss_bc:.6e}")
        
        elapsed_time = time.time() - start_time
        print("─" * 65)
        print(f"Training completed in {elapsed_time:.2f} seconds\n")
    
    def predict(self, x, t):
        """Predict solution at given points"""
        x = tf.cast(x, tf.float32)
        t = tf.cast(t, tf.float32)
        x_norm, t_norm = self._normalize_input(x, t)
        u_pred = self.model(tf.stack([x_norm, t_norm], axis=1))
        return u_pred.numpy().flatten()
    
    def evaluate_on_grid(self, n_test=100):
        """Evaluate solution on a test grid"""
        x_test = np.linspace(self.config.a, self.config.b, n_test).astype(np.float32)
        t_test = np.linspace(self.config.t_min, self.config.T, n_test).astype(np.float32)
        
        X, T = np.meshgrid(x_test, t_test)
        x_flat = X.flatten().astype(np.float32)
        t_flat = T.flatten().astype(np.float32)
        
        # Predictions
        u_pred = self.predict(x_flat, t_flat)
        u_pred = u_pred.reshape(X.shape)
        
        # Exact solution
        u_exact = self._exact_solution(x_flat, t_flat)
        u_exact = u_exact.reshape(X.shape)
        
        # Error
        error = np.abs(u_pred - u_exact)
        
        # Error metrics
        l2_error = np.sqrt(np.mean(error**2))
        linf_error = np.max(error)
        
        return x_test, t_test, X, T, u_pred, u_exact, error, l2_error, linf_error
    
    def plot_results(self, n_test=100):
        """Generate comprehensive visualizations"""
        
        # Evaluate on grid
        x_test, t_test, X, T, u_pred, u_exact, error, l2_error, linf_error = \
            self.evaluate_on_grid(n_test)
        
        print("\nEvaluation Metrics (Test Grid: {}×{})".format(n_test, n_test))
        print("─" * 50)
        print(f"L₂ Error:  {l2_error:.6e}")
        print(f"L∞ Error:  {linf_error:.6e}")
        print("─" * 50)
        
        # Create figure with subplots
        fig = plt.figure(figsize=(15, 12))
        
        # Plot 1: Training history
        ax1 = fig.add_subplot(2, 3, 1)
        ax1.semilogy(self.history['loss'], 'b-', linewidth=2, label='Total Loss')
        ax1.semilogy(self.history['loss_pde'], 'r--', linewidth=1.5, label='PDE Loss')
        ax1.semilogy(self.history['loss_ic'], 'g--', linewidth=1.5, label='IC Loss')
        ax1.semilogy(self.history['loss_bc'], 'orange', linestyle='--', linewidth=1.5, label='BC Loss')
        ax1.set_xlabel('Epoch', fontsize=11)
        ax1.set_ylabel('Loss', fontsize=11)
        ax1.set_title('Training History', fontsize=12, fontweight='bold')
        ax1.legend(fontsize=9)
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Predicted solution surface
        ax2 = fig.add_subplot(2, 3, 2, projection='3d')
        surf1 = ax2.plot_surface(X, T, u_pred, cmap='viridis', alpha=0.8, edgecolor='none')
        ax2.set_xlabel('x', fontsize=10)
        ax2.set_ylabel('t', fontsize=10)
        ax2.set_zlabel('u(x,t)', fontsize=10)
        ax2.set_title('Predicted Solution (PINN)', fontsize=12, fontweight='bold')
        fig.colorbar(surf1, ax=ax2, shrink=0.5)
        ax2.view_init(elev=25, azim=45)
        
        # Plot 3: Exact solution surface
        ax3 = fig.add_subplot(2, 3, 3, projection='3d')
        surf2 = ax3.plot_surface(X, T, u_exact, cmap='plasma', alpha=0.8, edgecolor='none')
        ax3.set_xlabel('x', fontsize=10)
        ax3.set_ylabel('t', fontsize=10)
        ax3.set_zlabel('u(x,t)', fontsize=10)
        ax3.set_title('Exact Solution', fontsize=12, fontweight='bold')
        fig.colorbar(surf2, ax=ax3, shrink=0.5)
        ax3.view_init(elev=25, azim=45)
        
        # Plot 4: Absolute error surface
        ax4 = fig.add_subplot(2, 3, 4, projection='3d')
        surf3 = ax4.plot_surface(X, T, error, cmap='hot', alpha=0.8, edgecolor='none')
        ax4.set_xlabel('x', fontsize=10)
        ax4.set_ylabel('t', fontsize=10)
        ax4.set_zlabel('|Error|', fontsize=10)
        ax4.set_title('Absolute Error', fontsize=12, fontweight='bold')
        fig.colorbar(surf3, ax=ax4, shrink=0.5)
        ax4.view_init(elev=25, azim=45)
        
        # Plot 5: Predicted vs Exact at final time
        ax5 = fig.add_subplot(2, 3, 5)
        ax5.plot(x_test, u_pred[-1, :], 'b-', linewidth=2.5, label='PINN')
        ax5.plot(x_test, u_exact[-1, :], 'r--', linewidth=2.5, label='Exact')
        ax5.fill_between(x_test, u_pred[-1, :], u_exact[-1, :], 
                         alpha=0.2, color='gray', label='Error')
        ax5.set_xlabel('x', fontsize=11)
        ax5.set_ylabel('u(x,T)', fontsize=11)
        ax5.set_title('Solution at Final Time (t=T)', fontsize=12, fontweight='bold')
        ax5.legend(fontsize=10)
        ax5.grid(True, alpha=0.3)
        
        # Plot 6: Error evolution
        ax6 = fig.add_subplot(2, 3, 6)
        l2_errors = [np.sqrt(np.mean(np.abs(u_pred[i, :] - u_exact[i, :])**2)) 
                     for i in range(len(t_test))]
        linf_errors = [np.max(np.abs(u_pred[i, :] - u_exact[i, :])) 
                       for i in range(len(t_test))]
        ax6.semilogy(t_test, l2_errors, 'b-', linewidth=2.5, label='L₂ Error')
        ax6.semilogy(t_test, linf_errors, 'r--', linewidth=2.5, label='L∞ Error')
        ax6.set_xlabel('Time t', fontsize=11)
        ax6.set_ylabel('Error Norm', fontsize=11)
        ax6.set_title('Error Evolution Over Time', fontsize=12, fontweight='bold')
        ax6.legend(fontsize=10)
        ax6.grid(True, alpha=0.3)
        
        plt.suptitle('Physics-Informed Neural Network for Burgers Equation (ν={})'.format(
            self.config.nu), fontsize=14, fontweight='bold', y=0.995)
        plt.tight_layout()
        plt.savefig('BurgersPINN_Results.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("\n✓ Figure saved: BurgersPINN_Results.png")
    
    def plot_temporal_evolution(self):
        """Plot solution evolution at different times"""
        x_test = np.linspace(self.config.a, self.config.b, 200).astype(np.float32)
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Select time points
        time_points = np.linspace(0, self.config.T, 5)
        
        # Predicted solution
        ax = axes[0]
        for t_val in time_points:
            t_array = np.full_like(x_test, t_val, dtype=np.float32)
            u_pred = self.predict(x_test, t_array)
            ax.plot(x_test, u_pred, linewidth=2, label=f't = {t_val:.3f}')
        
        ax.set_xlabel('x', fontsize=12)
        ax.set_ylabel('u(x,t)', fontsize=12)
        ax.set_title('PINN Predicted Solution', fontsize=13, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        # Error evolution
        ax = axes[1]
        for t_val in time_points:
            t_array = np.full_like(x_test, t_val, dtype=np.float32)
            u_pred = self.predict(x_test, t_array)
            u_exact = self._exact_solution(x_test, t_array)
            error = np.abs(u_pred - u_exact)
            ax.semilogy(x_test, error, linewidth=2, label=f't = {t_val:.3f}')
        
        ax.set_xlabel('x', fontsize=12)
        ax.set_ylabel('|Error|', fontsize=12)
        ax.set_title('Absolute Error Evolution', fontsize=13, fontweight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.suptitle('Temporal Evolution Analysis', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig('BurgersPINN_Temporal.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✓ Figure saved: BurgersPINN_Temporal.png")


# ============================================================================
# MAIN EXECUTION
# ============================================================================
if __name__ == "__main__":
    # Create configuration
    config = Config()
    
    # Initialize PINN
    pinn = BurgersPINN(config)
    
    # Train the model
    pinn.train()
    
    # Evaluate and visualize results
    pinn.plot_results(n_test=100)
    pinn.plot_temporal_evolution()
    
    print("\n" + "=" * 70)
    print("PINN Training and Evaluation Complete!")
    print("=" * 70)

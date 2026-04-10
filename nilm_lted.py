import pandas as pd
import numpy as np
from scipy.signal import medfilt, find_peaks
import matplotlib.pyplot as plt

def get_total_aggregate(file1, file2):
    """Merges the two split-phase mains channels into one total power signal."""
    print(f"--> 1. Merging {file1} and {file2} into Total Aggregate Power...")
    df1 = pd.read_csv(file1, sep=' ', header=None, names=['timestamp', 'power_1'])
    df2 = pd.read_csv(file2, sep=' ', header=None, names=['timestamp', 'power_2'])
    
    # Merge on the exact same timestamp to perfectly align the two phases
    df_merged = pd.merge(df1, df2, on='timestamp', how='inner')
    df_merged['total_power'] = df_merged['power_1'] + df_merged['power_2']
    
    return df_merged

def run_lted_pipeline(power_signal, timestamps, window_size=60, a=1.0, b=1.5):
    """Executes the LTED Algorithm on the aggregate power array."""
    print("--> 2. Applying Median Filter (Kernel=5)...")
    P_med = medfilt(power_signal, kernel_size=5)
    
    print("--> 3. Computing Absolute First Difference (ΔP)...")
    delta_P = np.abs(np.diff(P_med, prepend=P_med[0]))
    
    print(f"--> 4. Slicing data into {window_size}-sample windows...")
    trim_length = len(delta_P) - (len(delta_P) % window_size)
    trimmed_delta_P = delta_P[:trim_length]
    windows = trimmed_delta_P.reshape(-1, window_size)
    
    print("--> 5. Calculating local parameters (μ and σ)...")
    mu_w = np.mean(windows, axis=1)
    sigma_w = np.std(windows, axis=1, ddof=1) 
    
    print("--> 6. Calculating global baselines (Sp and Sa)...")
    Sp = np.mean(mu_w) + np.mean(sigma_w)
    Sa = Sp / 2
    
    print("--> 7. Scanning for Events...\n")
    events = []
    
    for i, window_data in enumerate(windows):
        if mu_w[i] > Sa:
            # Calculate threshold: Threshold = a*μ + b*σ (Using optimized REDD weights)
            threshold_a = (a * mu_w[i]) + (b * sigma_w[i])
            
            peaks, _ = find_peaks(window_data, height=threshold_a)
            
            for p in peaks:
                global_index = (i * window_size) + p
                events.append({
                    'index': global_index,
                    'timestamp': timestamps.iloc[global_index],
                    'jump_watts': delta_P[global_index],
                    'threshold_used': threshold_a
                })
                
    return P_med, events

# ==========================================
# Execution Block
# ==========================================
if __name__ == "__main__":
    # 1. Prepare the data
    mains_df = get_total_aggregate('channel_1.dat', 'channel_2.dat')
    power_array = mains_df['total_power'].values
    time_array = mains_df['timestamp']
    
    # 2. Run the Algorithm (Using paper's optimal weights a=1.0, b=1.5)
    filtered_signal, detected_events = run_lted_pipeline(power_array, time_array, window_size=60, a=1.0, b=1.5)
    
    print("="*45)
    print(f" ALGORITHM COMPLETE! TOTAL EVENTS: {len(detected_events)}")
    print("="*45)
    
    # Print the first 5 events to the console
    for i, event in enumerate(detected_events[:5]):
        readable_time = pd.to_datetime(event['timestamp'], unit='s')
        print(f"Event {i+1}: {readable_time} | Spiked {event['jump_watts']:.1f}W (Threshold: {event['threshold_used']:.1f}W)")

    # 3. Visualize the results (Plotting the first 10,000 seconds)
    plot_limit = 10000 
    
    plt.figure(figsize=(14, 6))
    plt.plot(power_array[:plot_limit], label='Total Aggregate Power (Ch1 + Ch2)', color='lightgray')
    plt.plot(filtered_signal[:plot_limit], label='Median Filtered Power', color='blue', alpha=0.7)
    
    for event in detected_events:
        idx = event['index']
        if idx < plot_limit:
            plt.scatter(idx, filtered_signal[idx], color='red', marker='X', s=70, zorder=5)

    plt.title('LTED Event Detection (REDD House 1 - Merged Mains)')
    plt.xlabel('Samples (Seconds)')
    plt.ylabel('Power Consumption (Watts)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
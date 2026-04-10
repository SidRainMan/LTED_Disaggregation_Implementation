import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
import numpy as np
from scipy.signal import medfilt, find_peaks
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import os
from itertools import combinations

# ==========================================
# CUSTOM ANIMATED SPINNER WIDGET
# ==========================================
class LoadingSpinner(tk.Label):
    def __init__(self, master, **kwargs):
        super().__init__(master, font=('Segoe UI', 12, 'bold'), fg='#4da6ff', bg='#1e1e1e', **kwargs)
        self.frames = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏']
        self.idx = 0
        self.spinning = False

    def start(self):
        self.spinning = True
        self.pack(side=tk.LEFT, padx=10)
        self.spin()

    def spin(self):
        if self.spinning:
            self.config(text=f"{self.frames[self.idx]} Processing...")
            self.idx = (self.idx + 1) % len(self.frames)
            self.after(80, self.spin)

    def stop(self):
        self.spinning = False
        self.pack_forget()

# ==========================================
# MAIN APPLICATION
# ==========================================
class LTEDSimulator(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("LTED-Disaggregation Simulator UI")
        self.geometry("1280x850")
        self.configure(bg="#1e1e1e")
        
        self.style = ttk.Style(self)
        self.style.theme_use('clam')
        self.style.configure(".", background="#1e1e1e", foreground="#ffffff", fieldbackground="#2d2d2d")
        self.style.configure("TNotebook", background="#1e1e1e", borderwidth=0)
        self.style.configure("TNotebook.Tab", background="#2d2d2d", foreground="#ffffff", padding=[15, 5])
        self.style.map("TNotebook.Tab", background=[("selected", "#007acc")])
        self.style.configure("TButton", background="#007acc", foreground="#ffffff", font=('Segoe UI', 10, 'bold'))
        self.style.map("TButton", background=[("active", "#005999"), ("disabled", "#333333")])
        self.style.configure("Treeview", background="#2d2d2d", foreground="#ffffff", fieldbackground="#2d2d2d", rowheight=25)
        self.style.map('Treeview', background=[('selected', '#007acc')])

        self.mains_df = None
        self.appliance_data = {}  
        self.appliance_averages = {} 
        self.events = [] 
        self.disaggregated_results = []
        self.verification_results = []
        
        self.create_widgets()

    def create_widgets(self):
        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.tab1 = ttk.Frame(self.notebook)
        self.tab2 = ttk.Frame(self.notebook)
        self.tab3 = ttk.Frame(self.notebook)

        self.notebook.add(self.tab1, text="1. Data & Tuning")
        self.notebook.add(self.tab2, text="2. Disaggregation")
        self.notebook.add(self.tab3, text="3. Verification")

        self.build_tab1()
        self.build_tab2()
        self.build_tab3()

    def build_tab1(self):
        footer = tk.Label(self.tab1, text="Made By Siddhant Manna, Zamin Ahmad, Owais Wani", 
                          bg="#1e1e1e", fg="#4da6ff", font=('Segoe UI', 11, 'bold italic'))
        footer.pack(side=tk.BOTTOM, anchor=tk.E, padx=10, pady=5)

        control_frame = ttk.Frame(self.tab1)
        control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)
        
        plot_frame = ttk.Frame(self.tab1)
        plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        ttk.Label(control_frame, text="1. Load Dataset", font=('Segoe UI', 12, 'bold')).pack(pady=(0,5), anchor=tk.W)
        frame_mains = ttk.Frame(control_frame); frame_mains.pack(fill=tk.X, pady=2)
        self.btn_load_mains = ttk.Button(frame_mains, text="Step 1: Select Mains (Ch 1 & 2)", command=self.trigger_load_mains)
        self.btn_load_mains.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.spinner_mains = LoadingSpinner(frame_mains)

        frame_apps = ttk.Frame(control_frame); frame_apps.pack(fill=tk.X, pady=2)
        self.btn_load_apps = ttk.Button(frame_apps, text="Step 2: Select Appliance Files", command=self.trigger_load_apps, state=tk.DISABLED)
        self.btn_load_apps.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.spinner_apps = LoadingSpinner(frame_apps)

        ttk.Label(control_frame, text="2. LTED Sensitivity Tuning", font=('Segoe UI', 12, 'bold')).pack(pady=(15,5), anchor=tk.W)
        
        a_frame = ttk.Frame(control_frame); a_frame.pack(fill=tk.X)
        ttk.Label(a_frame, text="a (Mean Mult.):").pack(side=tk.LEFT)
        self.entry_a = ttk.Entry(a_frame, width=8); self.entry_a.insert(0, "1.0"); self.entry_a.pack(side=tk.RIGHT)
        
        b_frame = ttk.Frame(control_frame); b_frame.pack(fill=tk.X, pady=5)
        ttk.Label(b_frame, text="b (Noise Mult.):").pack(side=tk.LEFT)
        self.entry_b = ttk.Entry(b_frame, width=8); self.entry_b.insert(0, "2.5"); self.entry_b.pack(side=tk.RIGHT)
        
        tk.Label(control_frame, text="(Increase 'b' to reduce noise)", font=('Segoe UI', 8, 'italic'), fg="#888", bg="#1e1e1e").pack(anchor=tk.W)

        frame_lted = ttk.Frame(control_frame); frame_lted.pack(fill=tk.X, pady=15)
        self.btn_lted = ttk.Button(frame_lted, text="RUN LTED DETECTION", command=self.trigger_lted)
        self.btn_lted.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.spinner_lted = LoadingSpinner(frame_lted)

        ttk.Label(control_frame, text="Signature Matrix:", font=('Segoe UI', 10, 'italic')).pack(pady=(5,0), anchor=tk.W)
        tree_frame = ttk.Frame(control_frame); tree_frame.pack(fill=tk.X, pady=5)
        self.avg_tree = ttk.Treeview(tree_frame, columns=("Appliance", "Draw"), show="headings", height=10)
        self.avg_tree.heading("Appliance", text="Appliance"); self.avg_tree.heading("Draw", text="Median Watts")
        self.avg_tree.column("Appliance", width=120); self.avg_tree.column("Draw", width=80)
        sb = ttk.Scrollbar(tree_frame, orient="vertical", command=self.avg_tree.yview); self.avg_tree.configure(yscrollcommand=sb.set)
        self.avg_tree.pack(side=tk.LEFT, fill=tk.X, expand=True); sb.pack(side=tk.RIGHT, fill=tk.Y)

        self.figure, self.ax = plt.subplots(figsize=(8, 5), facecolor='#1e1e1e')
        self.ax.set_facecolor('#2d2d2d'); self.ax.tick_params(colors='white')
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_frame); self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def trigger_load_mains(self):
        files = filedialog.askopenfilenames(title="Select Channel 1 & 2", filetypes=[("DAT files", "*.dat")])
        if len(files) != 2: return
        self.spinner_mains.start()
        self.after(50, lambda: self.load_mains(files))

    def load_mains(self, files):
        try:
            df1 = pd.read_csv(files[0], sep=' ', header=None, names=['timestamp', 'power_1'])
            df2 = pd.read_csv(files[1], sep=' ', header=None, names=['timestamp', 'power_2'])
            self.mains_df = pd.merge(df1, df2, on='timestamp', how='inner')
            self.mains_df['total_power'] = self.mains_df['power_1'] + self.mains_df['power_2']
            self.ax.clear(); self.ax.plot(self.mains_df['total_power'].values[:10000], color='#555555'); self.canvas.draw()
            self.btn_load_apps.config(state=tk.NORMAL)
        finally: self.spinner_mains.stop()

    def trigger_load_apps(self):
        files = filedialog.askopenfilenames(title="Select Appliance Channels", filetypes=[("DAT files", "*.dat")])
        if not files: return
        self.spinner_apps.start()
        self.after(50, lambda: self.load_appliances(files))

    def load_appliances(self, app_files):
        try:
            dir_path = os.path.dirname(app_files[0])
            label_file = os.path.join(dir_path, 'labels.dat')
            if not os.path.exists(label_file):
                label_file = filedialog.askopenfilename(title="Locate labels.dat")
            with open(label_file, 'r') as f:
                labels = {line.split()[0]: line.split()[1] for line in f if line.strip()}
            
            self.appliance_data.clear(); self.appliance_averages.clear()
            for item in self.avg_tree.get_children(): self.avg_tree.delete(item)

            for f in app_files:
                ch_num = os.path.basename(f).split('_')[1].split('.')[0]
                if ch_num in labels and labels[ch_num] != 'mains':
                    app_name = f"{labels[ch_num]} (Ch{ch_num})"
                    df = pd.read_csv(f, sep=' ', header=None, names=['timestamp', 'power'])
                    self.appliance_data[app_name] = df
                    on_p = df[df['power'] > 20]['power']
                    avg = on_p.median() if not on_p.empty else 0
                    self.appliance_averages[app_name] = avg
                    self.avg_tree.insert("", tk.END, values=(app_name, f"{avg:.1f}"))
        finally: self.spinner_apps.stop()

    def trigger_lted(self):
        if self.mains_df is None: return
        self.spinner_lted.start()
        self.after(50, self.execute_lted)

    def execute_lted(self):
        try:
            a = float(self.entry_a.get()); b = float(self.entry_b.get())
            p = self.mains_df['total_power'].values; ts = self.mains_df['timestamp']
            P_med = medfilt(p, kernel_size=5)
            delta_P = np.abs(np.diff(P_med, prepend=P_med[0]))
            
            n = 60; trim = len(delta_P) - (len(delta_P) % n)
            windows = delta_P[:trim].reshape(-1, n)
            mu_w = np.mean(windows, axis=1); sigma_w = np.std(windows, axis=1, ddof=1)
            Sa = (np.mean(mu_w) + np.mean(sigma_w)) / 2
            
            self.events = []
            for i, win in enumerate(windows):
                if mu_w[i] > Sa:
                    thresh = a * mu_w[i] + b * sigma_w[i]
                    peaks, _ = find_peaks(win, height=thresh)
                    for pk in peaks:
                        idx = (i * n) + pk
                        if delta_P[idx] > 30: 
                            self.events.append({'ts': ts.iloc[idx], 'jump': delta_P[idx], 'val': P_med[idx]})
            self.update_plot(p, P_med); self.populate_tab2_initial()
        finally: self.spinner_lted.stop()

    def update_plot(self, original, filtered):
        self.ax.clear(); plot_lim = min(10000, len(original))
        self.ax.plot(original[:plot_lim], color='#555555'); self.ax.plot(filtered[:plot_lim], color='#007acc')
        for ev in self.events:
            idx = self.mains_df.index[self.mains_df['timestamp'] == ev['ts']].tolist()[0]
            if idx < plot_lim: self.ax.scatter(idx, ev['val'], color='red', s=30, zorder=5)
        self.canvas.draw()

    def build_tab2(self):
        top = ttk.Frame(self.tab2); top.pack(fill=tk.X, pady=10, padx=10)
        self.btn_disag = ttk.Button(top, text="RUN DISAGGREGATION", command=self.trigger_disaggregation); self.btn_disag.pack(side=tk.LEFT)
        self.spinner2 = LoadingSpinner(top)
        tree_f = ttk.Frame(self.tab2); tree_f.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.event_tree = ttk.Treeview(tree_f, columns=("Time", "Jump", "Pred", "Match"), show="headings")
        self.event_tree.heading("Time", text="Timestamp"); self.event_tree.heading("Jump", text="Jump (W)"); self.event_tree.heading("Pred", text="Predicted Combination"); self.event_tree.heading("Match", text="Confidence")
        self.event_tree.tag_configure('match_green', foreground='#00ff00'); self.event_tree.tag_configure('match_blue', foreground='#4da6ff'); self.event_tree.tag_configure('match_yellow', foreground='#ffff4d'); self.event_tree.tag_configure('match_red', foreground='#ff4d4d')
        sb = ttk.Scrollbar(tree_f, orient="vertical", command=self.event_tree.yview); self.event_tree.configure(yscrollcommand=sb.set)
        self.event_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True); sb.pack(side=tk.RIGHT, fill=tk.Y)

    def populate_tab2_initial(self):
        for item in self.event_tree.get_children(): self.event_tree.delete(item)
        for ev in self.events: self.event_tree.insert("", tk.END, values=(pd.to_datetime(ev['ts'], unit='s'), f"{ev['jump']:.1f}", "Awaiting...", "-"))

    def trigger_disaggregation(self):
        self.spinner2.start(); self.after(50, self.execute_disaggregation)

    def execute_disaggregation(self):
        try:
            devs = list(self.appliance_averages.keys()); pwr = list(self.appliance_averages.values())
            combs = []
            for r in range(1, 3): combs.extend(combinations(range(len(devs)), r))
            self.disaggregated_results = []
            for idx, ev in enumerate(self.events):
                target = ev['jump']; best_m, best_p, min_d = "", 0, float('inf')
                for c in combs:
                    pred = sum(pwr[i] for i in c)
                    # DISAGGREGATION PENALTY REMOVED
                    d = abs(target - pred) 
                    if d < min_d: min_d, best_m, best_p = d, " + ".join([devs[i] for i in c]), pred
                self.disaggregated_results.append(best_m)
                pct = (min(target, best_p) / max(target, best_p) * 100) if max(target, best_p) > 0 else 0
                tag = 'match_green' if pct >= 85 else 'match_blue' if pct >= 70 else 'match_yellow' if pct >= 50 else 'match_red'
                self.event_tree.item(self.event_tree.get_children()[idx], values=(pd.to_datetime(ev['ts'], unit='s'), f"{target:.1f}", best_m, f"{pct:.1f}%"), tags=(tag,))
        finally: self.spinner2.stop()

    def build_tab3(self):
        top = ttk.Frame(self.tab3); top.pack(fill=tk.X, pady=10, padx=10)
        self.btn_verify = ttk.Button(top, text="VERIFY ACCURACY", command=self.trigger_verification); self.btn_verify.pack(side=tk.LEFT)
        self.spinner3 = LoadingSpinner(top); ttk.Button(top, text="💾 Export", command=self.export_results).pack(side=tk.RIGHT)
        
        noise_frame = ttk.Frame(top); noise_frame.pack(side=tk.RIGHT, padx=20)
        self.lbl_noise_count = tk.Label(noise_frame, text="Noise Events: 0", font=('Segoe UI', 10, 'bold'), fg="#ff4d4d", bg="#1e1e1e")
        self.lbl_noise_count.pack(side=tk.TOP, anchor=tk.E)
        self.lbl_noise_pct = tk.Label(noise_frame, text="Noise Percentage: 0.0%", font=('Segoe UI', 9), fg="#888", bg="#1e1e1e")
        self.lbl_noise_pct.pack(side=tk.TOP, anchor=tk.E)

        tree_f = ttk.Frame(self.tab3); tree_f.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        self.ver_tree = ttk.Treeview(tree_f, columns=("Time", "Pred", "Actual", "Status"), show="headings")
        self.ver_tree.heading("Time", text="Timestamp"); self.ver_tree.heading("Pred", text="Predicted"); self.ver_tree.heading("Actual", text="Ground Truth"); self.ver_tree.heading("Status", text="Status")
        self.ver_tree.tag_configure('match', foreground='#00ff00'); self.ver_tree.tag_configure('partial', foreground='#ffff4d'); self.ver_tree.tag_configure('miss', foreground='#ff4d4d')
        sb = ttk.Scrollbar(tree_f, orient="vertical", command=self.ver_tree.yview); self.ver_tree.configure(yscrollcommand=sb.set)
        self.ver_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True); sb.pack(side=tk.RIGHT, fill=tk.Y)

    def trigger_verification(self):
        self.spinner3.start(); self.after(50, self.execute_verification)

    def execute_verification(self):
        try:
            self.verification_results = []
            noise_counter = 0
            for item in self.ver_tree.get_children(): self.ver_tree.delete(item)
            
            for i, ev in enumerate(self.events):
                p, ts = self.disaggregated_results[i], ev['ts']
                act = []
                for app, df in self.appliance_data.items():
                    tm, pw = df['timestamp'].values, df['power'].values
                    s, e = np.searchsorted(tm, ts-3), np.searchsorted(tm, ts+3)
                    if s < e and (np.max(pw[s:e]) - np.min(pw[s:e])) > 25: act.append(app)
                
                p_set, a_set = set(p.split(" + ")), set(act)
                if p_set == a_set and len(a_set) > 0: stat, tag = "Perfect Match", 'match'
                elif len(p_set.intersection(a_set)) > 0: stat, tag = "Partial Match", 'partial'
                else: 
                    stat, tag = "Mislabeled", 'miss'
                    if not act: noise_counter += 1
                
                self.verification_results.append({'actual': " + ".join(act), 'status': stat})
                self.ver_tree.insert("", tk.END, values=(pd.to_datetime(ts, unit='s'), p, " + ".join(act) if act else "Noise", stat), tags=(tag,))
            
            total = len(self.events)
            pct = (noise_counter / total * 100) if total > 0 else 0
            self.lbl_noise_count.config(text=f"Noise Events: {noise_counter}")
            self.lbl_noise_pct.config(text=f"Noise Percentage: {pct:.1f}%")
            
        finally: self.spinner3.stop()

    def export_results(self):
        f = filedialog.asksaveasfilename(defaultextension=".csv")
        if not f: return
        data = [{'Time': pd.to_datetime(ev['ts'], unit='s'), 'Jump': ev['jump'], 'Pred': self.disaggregated_results[i], 'Actual': self.verification_results[i]['actual'], 'Status': self.verification_results[i]['status']} for i, ev in enumerate(self.events)]
        pd.DataFrame(data).to_csv(f, index=False); messagebox.showinfo("Saved", "Export Complete")

if __name__ == "__main__":
    app = LTEDSimulator(); app.mainloop()
# SPDX-License-Identifier: AGPL-3.0-only
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
from dataclasses import asdict
import threading,time
from pathlib import Path
import cv2
from PIL import Image,ImageTk
from .core import Config
from .pipeline import Pipeline,annotate

def launch(config):
    root=tk.Tk(); root.title('Raspberry Bovine Detector'); root.geometry('1150x780')
    panel=ttk.Frame(root,padding=8); panel.pack(side='left',fill='y'); view=ttk.Frame(root); view.pack(side='right',expand=True,fill='both')
    variables={}; defaults=asdict(config)
    choices={'source':['csi','usb','video','images'],'model':['yolo26n','yolo26s','yolo11n','yolo11s'],'backend':['ncnn','onnx','pytorch'],'imgsz':[320,416,480,640],'policy':['oldest','newest','block'],'rotation':[0,90,180,270],'perspective':['unknown','lateral','cenital','frontal','posterior','oblique']}
    keys=['source','input','camera','model','backend','weights','width','height','imgsz','fps','conf','iou','policy','rotation','perspective','output','duration']
    for i,k in enumerate(keys):
        ttk.Label(panel,text=k).grid(row=i,column=0,sticky='w'); v=tk.StringVar(value=str(defaults[k])); variables[k]=v
        widget=ttk.Combobox(panel,textvariable=v,values=choices[k],width=20,state='readonly') if k in choices else ttk.Entry(panel,textvariable=v,width=23)
        widget.grid(row=i,column=1,sticky='ew')
    for j,k in enumerate(('process_all','save_csv','save_jsonl','save_raw_video','save_video')):
        v=tk.BooleanVar(value=defaults[k]); variables[k]=v; ttk.Checkbutton(panel,text=k,variable=v).grid(row=len(keys)+j,column=0,columnspan=2,sticky='w')
    boxes=tk.BooleanVar(value=True); ttk.Checkbutton(panel,text='Bounding boxes',variable=boxes).grid(row=22,column=0,columnspan=2,sticky='w')
    label=ttk.Label(view); label.pack(expand=True); status=tk.StringVar(value='Ready'); ttk.Label(view,textvariable=status,wraplength=780).pack(fill='x')
    state={'pipe':None,'thread':None,'error':None,'shown':None,'photo':None}
    def start():
        if state['thread'] and state['thread'].is_alive(): return
        try:
            vals={k:type(defaults[k])(v.get()) for k,v in variables.items()}; pipe=Pipeline(Config(**{**defaults,**vals})); state.update(pipe=pipe,error=None,shown=None)
            def work():
                try: pipe.run()
                except Exception as e: state['error']=str(e)
            state['thread']=threading.Thread(target=work,daemon=True); state['thread'].start()
        except Exception as e: messagebox.showerror('Configuration',str(e))
    def action(name):
        p=state['pipe']
        if p: {'pause':p.pause.set,'resume':p.pause.clear,'stop':p.stop.set}[name]()
    def snapshot():
        p=state['pipe']
        if p and p.latest:
            img,ds,_=p.latest; path=p.path/'snapshots'; path.mkdir(exist_ok=True); cv2.imwrite(str(path/f'{time.time_ns()}.jpg'),annotate(img,ds) if boxes.get() else img)
    def browse():
        path=filedialog.askopenfilename()
        if path: variables['source'].set('video'); variables['input'].set(path)
    def reset():
        for k,v in variables.items(): v.set(getattr(Config(),k))
    for i,(name,fn) in enumerate([('Start',start),('Pause',lambda:action('pause')),('Resume',lambda:action('resume')),('Stop',lambda:action('stop')),('Snapshot',snapshot),('Open video',browse),('Reset',reset)]): ttk.Button(panel,text=name,command=fn).grid(row=23+i//2,column=i%2,sticky='ew')
    def refresh():
        p=state['pipe']
        if p and p.latest:
            img,ds,s=p.latest
            if state['shown']!=s['frame_id']:
                state['shown']=s['frame_id']; p.displayed+=1; im=Image.fromarray(cv2.cvtColor(annotate(img,ds) if boxes.get() else img,cv2.COLOR_BGR2RGB)); im.thumbnail((820,650)); state['photo']=ImageTk.PhotoImage(im); label.configure(image=state['photo'])
            status.set(f'Bovines in frame: {len(ds)} | inference {s["inference_ms"]:.1f} ms | {1000/max(s["inference_ms"],.001):.1f} FPS | capture {img.shape[1]}x{img.shape[0]} / {p.c.imgsz} | CPU {s["cpu_percent"]}% | RAM {s["rss_mb"]:.0f} MB | Temp {s["temperature_c"]} | captured {s["acquired"]} / processed {s["processed"]} / dropped {s["dropped"]}')
        if state['error']: status.set(state['error'])
        elif p and p.summary: status.set(f'Finished: {p.path} | {p.summary["pipeline_fps"]:.2f} FPS')
        root.after(80,refresh)
    def close():
        action('stop')
        if state['thread'] and state['thread'].is_alive(): root.after(100,close)
        else: root.destroy()
    root.protocol('WM_DELETE_WINDOW',close); refresh(); root.mainloop()

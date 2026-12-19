"""Trace the schedule to the raw forecasts and report cross-day handovers. No repairs."""
from pathlib import Path
import argparse, json, csv
from math import fsum
from collections import Counter
ROOT=Path(__file__).resolve().parents[2]

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def save(path,fields,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(fields)
        w.writerows(rows)

def audit(src, forecast):
    cfg=json.loads((ROOT/'code/optimization/parameters.json').read_text())
    N=cfg['site']['N']
    D=cfg['days']
    fc=read(forecast)
    assert [int(row['source_index_1based']) for row in fc]==list(range(721,889))
    reg=read(src/'employee_schedule.csv')
    personnel={int(r['employee']):[r[f'day_{i}'] for i in range(1,D+1)] for r in reg}
    assert len(reg)==N and set(personnel)==set(range(1,N+1))
    starts=[0,5,8,12,14,16]
    ends=[x+8 for x in starts]
    transitions=[]
    attendance=[]
    for eid,week in sorted(personnel.items()):
        assert set(week)<=set(['OFF']+[f'S{k}' for k in range(1,7)])
        attendance.append(D-week.count('OFF'))
        for d,(a,b) in enumerate(zip(week,week[1:]),1):
            if a=='S6' and b=='S1':
                transitions.append([eid,d,a,d+1,b,0])
    assert max(attendance)<=cfg['site']['max_attendance_days']
    shifts=read(src/'shift_counts.csv')
    daily=read(src/'daily_summary.csv')
    ids={int(r['shift']):list(map(int,r['employee_ids'].split(','))) for r in read(src/'day1_staff_ids.csv')}
    cp=[]
    days=[]
    for i in range(1,D+1):
        f=[float(r['y_pred_for_schedule']) for r in fc if int(r['forecast_day'])==i]
        assert len(f)==24 and min(f)>=0
        rows=sorted([r for r in shifts if int(r['day'])==i],key=lambda r:int(r['shift']))
        assert len(rows)==6
        counts=[]
        for k,r in enumerate(rows,1):
            emps=sorted(e for e,week in personnel.items() if week[i-1]==f'S{k}')
            if i==1:
                assert ids[k]==emps
            assert r['shift_time']==f'{starts[k-1]:02d}:00-{ends[k-1]:02d}:00'
            assert int(r['stage1_regular'])==len(emps)==int(r['stage2_regular'])
            assert int(r['stage1_temporary'])==int(r['stage2_temporary'])
            counts.append((len(emps),int(r['stage2_temporary'])))
        x,y=map(sum,zip(*counts))
        assert not y or x>=cfg['site']['O_threshold']*N
        assert [x,y,x+y]==[int(daily[i-1][col]) for col in ['regular_staff','temporary_staff','total_staff']]
        for t in ends:
            cap=sum((a*cfg['m']+b*cfg['n'])*min(8,max(0,t-s)) for (a,b),s in zip(counts,starts))
            demand=fsum(f[:t])
            slack=(cap-demand) if t==24 else (demand-cap)
            assert slack>=-1e-7
            cp.append([i,t,demand,cap,'>=' if t==24 else '<=',slack])
        days.append([i,fsum(f),x,y,x+y])
    save(src/'checkpoints.csv',['day','through_hour','demand','capacity','capacity_vs_demand','slack'],cp)
    save(src/'shift_transitions.csv',['employee','from_day','from_shift','next_day','next_shift','rest_hours'],transitions)
    out={'daily_day_forecast_regular_temp_total':days,'weekly_forecast':fsum(r[1] for r in days),
         'weekly_person_days':[sum(r[i] for r in days) for i in (2,3,4)],
         'regular_workdays_distribution':dict(Counter(attendance)),'checkpoints_passed':len(cp),
         'no_break_S6_to_S1':len(transitions),'people_with_no_break':len(set(r[0] for r in transitions)),
         'scope':'Six day boundaries inside the seven-day horizon. Inter-shift rest is not constrained.'}
    print(out)
    (src/'audit.json').write_text(json.dumps(out,indent=2),encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--forecast', type=Path, default=ROOT/'data/SC1_forecast.csv')
    parser.add_argument('--results', type=Path, default=ROOT/'results/SC1')
    args = parser.parse_args()
    audit(args.results, args.forecast)

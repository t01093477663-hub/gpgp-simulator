"""[2~3단계] Orange3 위젯을 실제로 실행해 .ows 저장, 평가표와 예측 CSV 추출
실행: QT_QPA_PLATFORM=offscreen python pipeline/2_build_orange_workflow.py  (Orange3, Orange3-Geo, PyQt6, PyQt6-WebEngine 필요)"""
import os,sys,time,logging
os.environ.setdefault('QTWEBENGINE_DISABLE_SANDBOX','1')
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),'..'));os.chdir(ROOT)
from AnyQt.QtWidgets import QApplication
from AnyQt.QtCore import Qt
QApplication.setAttribute(Qt.AA_ShareOpenGLContexts)
import AnyQt.QtWebEngineWidgets
app=QApplication(sys.argv)
from AnyQt.QtGui import QFont;app.setFont(QFont('NanumGothic',10))
from orangecanvas.registry import WidgetRegistry
from orangewidget.workflow.discovery import WidgetDiscovery
from orangewidget.workflow.config import Config
from orangewidget.workflow.widgetsscheme import WidgetsScheme
from orangecanvas.scheme import SchemeNode,SchemeLink,SchemeTextAnnotation
from importlib.metadata import entry_points
reg=WidgetRegistry();d=WidgetDiscovery(reg)
d.run([e for e in entry_points(group='orange.widgets') if e.value.startswith(('Orange.widgets','orangecontrib.geo'))])
s=WidgetsScheme();s.title='GPGP 집적 예측 모델';s.set_runtime_env('basedir',ROOT)
wm=s.widget_manager;wm.set_creation_policy(wm.Immediate)
def spin(t):
    e=time.time()+t
    while time.time()<e: app.processEvents();time.sleep(.01)
def add(q,title,pos):
    n=SchemeNode(reg.widget(q),title=title,position=pos);s.add_node(n);return n,s.widget_for_node(n)
W='Orange.widgets.'
fn,f=add(W+'data.owfile.OWFile','File: gpgp_ocean_data.csv',(100,300))
f.add_path(os.path.join(ROOT,'gpgp_ocean_data.csv'));f.source=0;f.load_data();spin(1)
FEAT={'latitude','longitude_360','current_speed_ms','wind_speed_ms','wind_weight','convergence_index'}
from Orange.data import ContinuousVariable
for v in f.domain_editor.variables:      # [이름, 타입, 역할, 값, 표시]
    v[2]=0 if v[0] in FEAT else 1 if v[0]=='log_density' else 2;v[1]=ContinuousVariable
f.apply_domain_edit();spin(1)
tn,tb=add(W+'data.owtable.OWTable','Data Table (정제 확인)',(300,100))
gn,g=add('orangecontrib.geo.widgets.owmap.OWMap','Geo Map (1차 매핑)',(300,520))
rn,r=add(W+'model.owrandomforest.OWRandomForest','Random Forest',(330,220))
r.n_estimators=100;r.use_random_state=True;r.apply()
ln,l=add(W+'model.owlinearregression.OWLinearRegression','Linear Regression',(330,320))
en,e=add(W+'model.owtree.OWTreeLearner','Tree',(330,420));e.apply()
sn,t=add(W+'evaluate.owtestandscore.OWTestAndScore','Test & Score (5겹 교차검증)',(570,180))
pn,p=add(W+'evaluate.owpredictions.OWPredictions','Predictions',(570,400))
an,a=add(W+'data.owsave.OWSave','Save Data (예측값 저장)',(790,400))
def link(x,o,y,i): s.add_link(SchemeLink(x,x.output_channel(o),y,y.input_channel(i)))
link(fn,'Data',tn,'Data');link(fn,'Data',gn,'Data');spin(1)
for m in(rn,ln,en):
    link(fn,'Data',m,'Data');link(m,'Learner',sn,'Learner');link(m,'Model',pn,'Predictors')
link(fn,'Data',sn,'Data');link(fn,'Data',pn,'Data')
q=[c.name for c in pn.description.outputs];link(pn,'Predictions',an,'Data')
T=time.time()
while time.time()-T<240:
    spin(1)
    if t.results if hasattr(t,'results') else False: break
    m=t.score_table.model
    if m.rowCount()==3 and all(m.data(m.index(i,3)) not in(None,'') for i in range(3)) and a.data is not None: break
spin(3);m=t.score_table.model
hd=[m.headerData(c,Qt.Horizontal) for c in range(m.columnCount())]
print(hd)
with open('data/model_scores.csv','w') as o:
    o.write('model,RMSE,R2\n')
    for i in range(m.rowCount()):
        z={h:m.data(m.index(i,c)) for c,h in enumerate(hd)};print(z);o.write(f"{z['Model']},{z['RMSE']},{z['R2']}\n")
out=a.data;print(out.domain)
a.filter=[z for z in a.get_filters() if '(*.csv)' in z][0];a.add_type_annotations=False;a.auto_save=False
a.filename=os.path.join(ROOT,'gpgp_predicted_result.csv');a.do_save();print(a.filename,os.path.getsize(a.filename))
g.attr_lat=f.data.domain['latitude'];g.attr_lon=f.data.domain['longitude_360']
s.add_annotation(SchemeTextAnnotation((60,20,720,40),'GPGP 플라스틱 집적 밀도 예측: 타겟 log_density / 입력 위도, 경도, 유속, 풍속, 바람 가중치, 수렴 지수'))
s.sync_node_properties()
s.save_to(open('gpgp_prediction_model.ows','wb'),pretty=True,pickle_fallback=True)
from orangecanvas.canvas.scene import CanvasScene
from AnyQt.QtGui import QImage,QPainter,QColor
from orangecanvas.document.schemeedit import SchemeEditWidget
ed=SchemeEditWidget();ed.setRegistry(reg);ed.setScheme(s);ed.resize(1200,800);ed.show();spin(1);sc=ed.scene()
b=sc.itemsBoundingRect().adjusted(-20,-20,20,20);im=QImage(int(b.width()*2),int(b.height()*2),QImage.Format_RGB32);im.fill(QColor('white'))
qp=QPainter(im);qp.setRenderHint(QPainter.Antialiasing);sc.render(qp,source=b);qp.end();im.save('data/orange_workflow.png')
t.resize(900,420);t.show();spin(1);t.grab().save('data/orange_test_and_score.png')
print('ok');sys.stdout.flush();os._exit(0)

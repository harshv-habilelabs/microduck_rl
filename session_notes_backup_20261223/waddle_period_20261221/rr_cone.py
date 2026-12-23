import sys
sys.path.insert(0,'~/Library/Application Support/Claude/scratch-workspaces/18a84b78-ff43-4d80-a024-993198982c45/134fbde0-713c-44fc-9e0b-5522a0a47366/scratch-2026-12-01-8c5658/md_cloud_wt/scripts')
import robot_regression as rr
cone=sys.argv.pop(1)
if cone=='elliptic':
    oi=rr.StandSim.__init__
    def ni(self,*a,**k):
        oi(self,*a,**k); self.m.opt.cone=1; self.m.opt.impratio=10.0
    rr.StandSim.__init__=ni
rr.main()

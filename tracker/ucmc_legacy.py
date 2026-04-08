
from __future__ import print_function

import numpy as np
from lap import lapjv


from .kalman import KalmanTracker,TrackStatus
import os as _os
_USE_MEKF = _os.path.exists(_os.path.join(_os.path.dirname(__file__), 'mekf_weights.pth'))
if _USE_MEKF:
    try:
        from .mekf_tracker import MeKFTracker, create_mekf_tracker
    except Exception:
        _USE_MEKF = False


def linear_assignment(cost_matrix, thresh):
    if cost_matrix.size == 0:
        return np.empty((0, 2), dtype=int), tuple(range(cost_matrix.shape[0])), tuple(range(cost_matrix.shape[1]))
    matches, unmatched_a, unmatched_b = [], [], []
    cost, x, y = lapjv(cost_matrix, extend_cost=True, cost_limit=thresh)
    for ix, mx in enumerate(x):
        if mx >= 0:
            matches.append([ix, mx])
    unmatched_a = np.where(x < 0)[0]
    unmatched_b = np.where(y < 0)[0]
    matches = np.asarray(matches)
    return matches, unmatched_a, unmatched_b

class UCMCTrack(object):
    def __init__(self,a1,a2,wx, wy,vmax, max_age, fps, dataset, high_score, use_cmc,detector = None):
        self.wx = wx
        self.wy = wy
        self.vmax = vmax
        self.dataset = dataset
        self.high_score = high_score
        self.max_age = max_age
        self.a1 = a1
        self.a2 = a2
        self.dt = 1.0/fps

        self.use_cmc = use_cmc

        self.trackers = []
        self.confirmed_idx = []
        self.coasted_idx = []
        self.tentative_idx = []

        self.detector = detector


    def update(self, dets,frame_id):
        
        self.data_association(dets,frame_id)
        
        self.associate_tentative(dets)
        
        self.initial_tentative(dets)
        
        self.delete_old_trackers()
        
        self.update_status(dets)
    
    def data_association(self, dets,frame_id):
        # Separate detections into high score and low score
        detidx_high = []
        detidx_low = []
        for i in range(len(dets)):
            if dets[i].conf >= self.high_score:
                detidx_high.append(i)
            else:
                detidx_low.append(i)

        # Predcit new locations of tracks
        for track in self.trackers:
            track.predict()
            if self.use_cmc:
                x,y = self.detector.cmc(track.kf.x[0,0],track.kf.x[2,0],track.w,track.h,frame_id)
                track.kf.x[0,0] = x
                track.kf.x[2,0] = y
            # Also predict MeKF if attached
            mekf = getattr(track, '_mekf', None)
            if mekf is not None:
                try:
                    mekf.predict()
                except Exception:
                    pass
        
        trackidx_remain = []
        self.detidx_remain = []

        # Associate high score detections with tracks
        trackidx = self.confirmed_idx + self.coasted_idx
        num_det = len(detidx_high)
        num_trk = len(trackidx)

        for trk in self.trackers:
            trk.detidx = -1

        if num_det*num_trk > 0:
            cost_matrix = np.zeros((num_det, num_trk))
            for i in range(num_det):
                det_idx = detidx_high[i]
                for j in range(num_trk):
                    trk_idx = trackidx[j]
                    base_cost = self.trackers[trk_idx].distance(dets[det_idx].y, dets[det_idx].R)
                    # Height consistency penalty
                    h_trk = self.trackers[trk_idx].h
                    h_det = dets[det_idx].bb_height
                    h_cost = 0.0
                    if h_trk > 0:
                        h_ratio = abs(h_det - h_trk) / h_trk
                        h_cost = 32.0 * h_ratio * h_ratio
                    # IoU-based gating: if bboxes don't overlap at all, add large penalty
                    iou_penalty = 0.0
                    trk_detidx = self.trackers[trk_idx].detidx
                    if hasattr(self.trackers[trk_idx], 'last_bb') and self.trackers[trk_idx].last_bb is not None:
                        lb = self.trackers[trk_idx].last_bb
                        # Use MeKF predicted bbox for coasted tracks if available
                        mekf = getattr(self.trackers[trk_idx], '_mekf', None)
                        if mekf is not None and self.trackers[trk_idx].death_count >= 1:
                            pred_tlwh = mekf.get_predicted_tlwh()
                            if pred_tlwh is not None:
                                lb = pred_tlwh.tolist()
                        db = [dets[det_idx].bb_left, dets[det_idx].bb_top, dets[det_idx].bb_width, dets[det_idx].bb_height]
                        # C-BIoU: expand bbox by buffer proportional to death_count
                        buf = min(self.trackers[trk_idx].death_count * 0.05, 0.5)
                        lb_x = lb[0] - lb[2] * buf / 2
                        lb_y = lb[1] - lb[3] * buf / 2
                        lb_w = lb[2] * (1 + buf)
                        lb_h = lb[3] * (1 + buf)
                        x1 = max(lb_x, db[0])
                        y1 = max(lb_y, db[1])
                        x2 = min(lb_x+lb_w, db[0]+db[2])
                        y2 = min(lb_y+lb_h, db[1]+db[3])
                        inter = max(0, x2-x1) * max(0, y2-y1)
                        area1 = lb_w*lb_h
                        area2 = db[2]*db[3]
                        union = area1 + area2 - inter
                        iou = inter / max(union, 1e-6)
                        if iou < 0.01:
                            iou_penalty = 10.0
                    cost_matrix[i,j] = base_cost + h_cost + iou_penalty

            matched_indices,unmatched_a,unmatched_b = linear_assignment(cost_matrix, self.a1)
            
            for i in unmatched_a:
                self.detidx_remain.append(detidx_high[i])
            for i in unmatched_b:
                trackidx_remain.append(trackidx[i])
            
            for i,j in matched_indices:
                det_idx = detidx_high[i]
                trk_idx = trackidx[j]
                self.trackers[trk_idx].update(dets[det_idx].y, dets[det_idx].R)
                # Update attached MeKF with image bbox
                mekf = getattr(self.trackers[trk_idx], '_mekf', None)
                if mekf is not None:
                    try:
                        mekf.update(dets[det_idx].y, dets[det_idx].R,
                            bb_left=dets[det_idx].bb_left, bb_top=dets[det_idx].bb_top,
                            bb_width=dets[det_idx].bb_width, bb_height=dets[det_idx].bb_height)
                    except Exception:
                        pass
                self.trackers[trk_idx].death_count = 0
                self.trackers[trk_idx].detidx = det_idx
                self.trackers[trk_idx].status = TrackStatus.Confirmed
                dets[det_idx].track_id = self.trackers[trk_idx].id

        else:
            self.detidx_remain = detidx_high
            trackidx_remain = trackidx

        
        # Associate low score detections with remain tracks
        num_det = len(detidx_low)
        num_trk = len(trackidx_remain)
        if num_det*num_trk > 0:
            cost_matrix = np.zeros((num_det, num_trk))
            for i in range(num_det):
                det_idx = detidx_low[i]
                for j in range(num_trk):
                    trk_idx = trackidx_remain[j]
                    base_cost = self.trackers[trk_idx].distance(dets[det_idx].y, dets[det_idx].R)
                    h_trk = self.trackers[trk_idx].h
                    h_det = dets[det_idx].bb_height
                    h_cost = 0.0
                    if h_trk > 0:
                        h_ratio = abs(h_det - h_trk) / h_trk
                        h_cost = 32.0 * h_ratio * h_ratio
                    iou_penalty = 0.0
                    if hasattr(self.trackers[trk_idx], 'last_bb') and self.trackers[trk_idx].last_bb is not None:
                        lb = self.trackers[trk_idx].last_bb
                        db = [dets[det_idx].bb_left, dets[det_idx].bb_top, dets[det_idx].bb_width, dets[det_idx].bb_height]
                        # Small C-BIoU buffer for low-conf stage
                        buf2 = min(self.trackers[trk_idx].death_count * 0.03, 0.3)
                        lb2_x = lb[0] - lb[2]*buf2/2
                        lb2_y = lb[1] - lb[3]*buf2/2
                        lb2_w = lb[2]*(1+buf2)
                        lb2_h = lb[3]*(1+buf2)
                        x1 = max(lb2_x, db[0])
                        y1 = max(lb2_y, db[1])
                        x2 = min(lb2_x+lb2_w, db[0]+db[2])
                        y2 = min(lb2_y+lb2_h, db[1]+db[3])
                        inter = max(0, x2-x1) * max(0, y2-y1)
                        area1 = lb2_w*lb2_h
                        area2 = db[2]*db[3]
                        union = area1 + area2 - inter
                        iou = inter / max(union, 1e-6)
                        if iou < 0.01:
                            iou_penalty = 10.0
                    cost_matrix[i,j] = base_cost + h_cost + iou_penalty

            matched_indices,unmatched_a,unmatched_b = linear_assignment(cost_matrix,self.a2)
            

            for i in unmatched_b:
                trk_idx = trackidx_remain[i]
                self.trackers[trk_idx].status = TrackStatus.Coasted
                # self.trackers[trk_idx].death_count += 1
                self.trackers[trk_idx].detidx = -1

            for i,j in matched_indices:
                det_idx = detidx_low[i]
                trk_idx = trackidx_remain[j]
                self.trackers[trk_idx].update(dets[det_idx].y, dets[det_idx].R)
                self.trackers[trk_idx].death_count = 0
                self.trackers[trk_idx].detidx = det_idx
                self.trackers[trk_idx].status = TrackStatus.Confirmed
                dets[det_idx].track_id = self.trackers[trk_idx].id


    def associate_tentative(self, dets):
        num_det = len(self.detidx_remain)
        num_trk = len(self.tentative_idx)

        cost_matrix = np.zeros((num_det, num_trk))
        for i in range(num_det):
            det_idx = self.detidx_remain[i]
            for j in range(num_trk):
                trk_idx = self.tentative_idx[j]
                base_cost = self.trackers[trk_idx].distance(dets[det_idx].y, dets[det_idx].R)
                h_trk = self.trackers[trk_idx].h
                h_det = dets[det_idx].bb_height
                h_cost = 0.0
                if h_trk > 0:
                    h_ratio = abs(h_det - h_trk) / h_trk
                    h_cost = 32.0 * h_ratio * h_ratio
                cost_matrix[i,j] = base_cost + h_cost
            
        matched_indices,unmatched_a,unmatched_b = linear_assignment(cost_matrix,self.a1)

        for i,j in matched_indices:
            det_idx = self.detidx_remain[i]
            trk_idx = self.tentative_idx[j]
            self.trackers[trk_idx].update(dets[det_idx].y, dets[det_idx].R)
            self.trackers[trk_idx].death_count = 0
            self.trackers[trk_idx].birth_count += 1
            self.trackers[trk_idx].detidx = det_idx
            dets[det_idx].track_id = self.trackers[trk_idx].id
            if self.trackers[trk_idx].birth_count >= 2:
                self.trackers[trk_idx].birth_count = 0
                self.trackers[trk_idx].status = TrackStatus.Confirmed

        for i in unmatched_b:
            trk_idx = self.tentative_idx[i]
            # self.trackers[trk_idx].death_count += 1
            self.trackers[trk_idx].detidx = -1

    
        unmatched_detidx = []
        for i in unmatched_a:
            unmatched_detidx.append(self.detidx_remain[i])
        self.detidx_remain = unmatched_detidx

            
    
    def initial_tentative(self,dets):
        for i in self.detidx_remain:
            trk = KalmanTracker(dets[i].y, dets[i].R, self.wx, self.wy, self.vmax,
                                dets[i].bb_width, dets[i].bb_height, self.dt)
            # Attach MeKF as auxiliary predictor for better bbox prediction
            if _USE_MEKF:
                try:
                    mekf_trk = create_mekf_tracker(dets[i].y, dets[i].R, self.wx, self.wy, self.vmax,
                                                    dets[i].bb_width, dets[i].bb_height, self.dt)
                    mekf_trk.set_image_bbox(dets[i].bb_left, dets[i].bb_top, dets[i].bb_width, dets[i].bb_height)
                    trk._mekf = mekf_trk
                except Exception:
                    trk._mekf = None
            self.trackers.append(trk)
            self.trackers[-1].status = TrackStatus.Tentative
            self.trackers[-1].detidx = i
            self.trackers[-1].last_bb = [dets[i].bb_left, dets[i].bb_top, dets[i].bb_width, dets[i].bb_height]
        self.detidx_remain = []

    def delete_old_trackers(self):
        i = len(self.trackers)
        for trk in reversed(self.trackers):
            trk.death_count += 1
            i -= 1 
            if ( trk.status == TrackStatus.Coasted and trk.death_count >= self.max_age) or ( trk.status == TrackStatus.Tentative and trk.death_count >= 2):
                  self.trackers.pop(i)

    def update_status(self,dets):
        self.confirmed_idx = []
        self.coasted_idx = []
        self.tentative_idx = []
        for i in range(len(self.trackers)):

            detidx = self.trackers[i].detidx
            if detidx >= 0 and detidx < len(dets):
                alpha = 0.3
                self.trackers[i].h = alpha * dets[detidx].bb_height + (1 - alpha) * self.trackers[i].h
                self.trackers[i].w = alpha * dets[detidx].bb_width + (1 - alpha) * self.trackers[i].w
                self.trackers[i].last_bb = [dets[detidx].bb_left, dets[detidx].bb_top, dets[detidx].bb_width, dets[detidx].bb_height]

            if self.trackers[i].status == TrackStatus.Confirmed:
                self.confirmed_idx.append(i)
            elif self.trackers[i].status == TrackStatus.Coasted:
                self.coasted_idx.append(i)
            elif self.trackers[i].status == TrackStatus.Tentative:
                self.tentative_idx.append(i)

        

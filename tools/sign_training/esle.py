"""Ortak levha listesi: anahtar | fr | de/be/nl ortak adlari (Panoramax sinif adlari)"""
T="""
stop|AB4|stop
give_way|AB3|give_way
no_entry|B1 B1j|no_entry
no_vehicles|B0|no_way
no_left|B2a|no_turn:left
no_right|B2b|no_turn:right
no_uturn|B2c|no_u_turn
no_overtaking|B3|no_overtaking
no_overtaking_truck|B3a|no_overtaking:hgv
no_truck|B8|no_hgv
no_pedestrian|B9a|no_pedestrian
no_bicycle|B9b|no_bicycle
no_motorcycle|B9h|no_motorcycle
no_motor|B7a B7b|no_car no_car_motorcycle
no_bus|B9f|no_bus
no_tractor|B9d|no_agriculture
no_dangerous|B18a B18b B18c|no_dangerous no_dangerous_liquid
no_horn|B16|
max_width|B11|maxwidth
max_height|B12|maxheight
max_weight|B13|maxweight
max_axle|B13a|maxaxleweight
max_length||maxlength
no_parking|B6a1 B6a2 B6a3|no_parking no_parking:1-15 no_parking:16-31
no_stopping|B6d B6d-M4b B6d-M6a B6d-M6c B6d-M6h B6d-M6i B6d-M6k B6D-M6j|no_stop
give_oncoming|B15|priority:backward
min_distance|B17|min_distance
end_all|B31|no:end
end_no_overtaking|B34 B34a|no_overtaking:end no_overtaking:hgv:end
end_speed|B33-30 B33-50 B33-70 B33-90|maxspeed:end
zone_30|B30|zone:30
zone_30_end|B51|zone:30:end
zone_no_parking|B6b1 B6b2 B6b3 B6b4|zone:no_parking
go_right|B21-1 B21c1|arrow_right arrow_turn_right
go_left|B21-2 B21c2|arrow_left arrow_turn_left
go_straight|B21b|arrow_through
go_straight_right|B21d1|arrow_turn_right_through
go_straight_left|B21d2|arrow_turn_left_through
go_left_right|B21e|arrow_turn_left_right
keep_right|B21a1|arrow_right_down
keep_left|B21a2|arrow_left_down
roundabout|B21z1|roundabout
bike_path|B22a C113|bicycle:start
walk_path|B22b|pedestrian:start
bike_walk_path|C115z z1 z2|pedestrian_bicycle:start pedestrian_bicycle:designated
bus_lane|B27a|bus:start
snow_chains|B26|
priority|AB6|priority:start
priority_end|AB7|priority:end
oncoming_waits|C18|priority:forward
one_way|C12|oneway
dead_end|C13a|no_exit noexit no_exit:car
crosswalk|C20a|pedestrian_crossing
parking|C1a C1b C1c|parking parking:car parking:payment parking:disc parking:covered
parking_disabled|C1x2|parking:disabled
motorway|C207|motorway:start
motorway_end|C208|motorway:end
expressway|C107|trunk:start
expressway_end|C108|trunk:end
living_street|B52|
hospital|C2|
bus_stop|C6|
tunnel|C111|tunnel:start
gas|CE15a CE15c|gas_station
speed_camera|SR3|
curve_right|A1a|hazard:right_turn
curve_left|A1b|hazard:left_turn
curves_right|A1c|hazard:zigzag
curves_left|A1d|hazard:zigzag:left hazard:zigzag_left
bumpy|A2a AK2|hazard:bumps
bump|A2b C27|hazard:bump
narrow|A3 AK3|hazard:narrow_both
narrow_right|A3a|hazard:narrow_right
narrow_left|A3b|hazard:narrow_left
slippery|A4 AK4|hazard:slippery
moving_bridge|A6|hazard:moving_bridge
level_crossing|A7|hazard:level_crossing
train|A8|hazard:train hazard:train2
tram|A9|hazard:tram
children|A13a|hazard:school
crosswalk_ahead|A13b|hazard:pedestrian_crossing
danger|A14 AK14|hazard
cattle|A15a1 A15a2|hazard:animals
wild_animals|A15b|hazard:wild_animals
steep|A16|hazard:incline
signals|A17 AK17|hazard:traffic_signal
two_way|A18|hazard:bothways
rocks|A19|hazard:rocks
quay|A20|hazard:dock
cyclists|A21|hazard:bicycle
airport|A23|hazard:airport
side_wind|A24|hazard:wind
ice||hazard:ice
road_works|AK5|hazard:road_works
queue|AK30|hazard:traffic_jam
gravel|AK22|hazard:gravel
crossroad|AB1|hazard:crossing
side_road|AB2|hazard:intersection hazard:intersection:left hazard:intersection:right hazard:intersection_left hazard:intersection_right
roundabout_ahead|AB25|hazard:roundabout
sharp_curve||arrow:red arrow:other:red
none|A00 z0 zBAN PEI z-feux Azz|bad bad:back bad:buildings bad:round bad:windows traffic_signal
"""
SPEEDS=[5,10,15,20,25,30,35,40,45,50,55,60,65,70,75,80,85,90,100,110,120,130,140]
KEYS=[l.split("|")[0] for l in T.split("\n") if l]; KEYS.remove("none")
CLASSES=["none","other"]+[f"speed_{v}" for v in SPEEDS]+KEYS
US=["us_speed_%d"%v for v in range(5,90,5)]+"""us_curve_right us_curve_left us_turn_right us_turn_left us_curves_right us_curves_left us_sharp_curve us_crossroad us_side_road
us_t_junction us_roundabout_ahead us_stop_ahead us_yield_ahead us_signals us_merge us_lane_ends us_divided_road us_two_way us_narrow us_steep us_bump us_dip us_slippery us_train
us_cyclists us_crosswalk_ahead us_wild_animals us_cattle us_max_height us_children us_road_works us_no_overtaking us_one_way us_no_parking us_keep_right us_wrong_way us_dead_end us_max_weight us_railroad""".split()
CLASSES+=US
M={"fr":{},"x":{}}
for l in T.split("\n"):
    if l:
        k,f,x=l.split("|")
        for a in f.split(): M["fr"][a]=k
        for a in x.split(): M["x"][a]=k
for v in SPEEDS: M["fr"][f"B14-{v}"]=M["x"][f"maxspeed:{v}"]=f"speed_{v}"
BELIRSIZ=set("J5 B7x B9g B16z C20b C20c A15c C5 C115 CE14 B5c C4a AKz z11-zone30-radar hazard:horse no_moped no_car_bicycle no_agriculture_bicycle no_parking:bicycle speed bothways arrow_left_right arrow:other arrow_left_rect arrow_right_rect hazard:other hazard:moped bicycle_crossing traffic_calming parking:disabled2 zone:50 zone:60 zone:20 zone:30 ".split())-{"zone:30"}
def sinif(ulke,ad):
    m=M["fr" if ulke=="fr" else "x"]
    return m.get(ad) or (None if ad in BELIRSIZ else "other")
if __name__=="__main__": print(len(CLASSES),len(US))

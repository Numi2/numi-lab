#include <metal_stdlib>
#include "metalrobo/engine_types.h"
#include "ClothTypes.h"
using namespace metal;
using namespace nccloth;
struct PadBinding { uint left,right,substep,control;float friction,stiffness,radius,pad; };
inline float3 center(MRArticulatedBodyPoseGPU pose) {
    // Inner pad surface relative to finger COM from the Franka tactile model.
    // The contact sphere is recessed by its radius along local +y.
    float3 local=float3(0,-.018305f+.008f,.0232825f);
    float4 q=pose.orientation;return pose.position.xyz+local+2*cross(q.xyz,cross(q.xyz,local)+q.w*local);
}
kernel void towel_predict_pads(device const MRArticulatedBodyPoseGPU* pose [[buffer(0)]],
                              device const float4* previousStart [[buffer(1)]],device PadMotion* pads [[buffer(2)]],
                              device const uint* reset [[buffer(3)]],constant PadBinding& spec [[buffer(4)]],
                              uint i [[thread_position_in_grid]]){
    auto body=pose[i?spec.right:spec.left];float3 c=center(body);
    float4 prior=previousStart[i];float3 d=prior.w&&!(spec.substep==0 && reset[spec.control])?c-prior.xyz:float3(0);
    pads[i]={float4(c,spec.radius),float4(c+d,spec.radius),body.position,float4(spec.friction,spec.stiffness,1,.003f)};
}
kernel void towel_actual_pads(device const MRArticulatedBodyPoseGPU* pose [[buffer(0)]],device const PadMotion* pred [[buffer(1)]],
                             device PadMotion* actual [[buffer(2)]],constant PadBinding& spec [[buffer(3)]],
                             uint i [[thread_position_in_grid]]){
    auto body=pose[i?spec.right:spec.left];actual[i]=pred[i];actual[i].end=float4(center(body),spec.radius);actual[i].bodyOrigin=body.position;
}
kernel void towel_apply_wrenches(device const PadResult* forces [[buffer(0)]],device const uint* bad [[buffer(1)]],
                         device MRABABodyWrenchGPU* wrench [[buffer(2)]],device MRMetalWorldStatusGPU* status [[buffer(3)]],
                         constant PadBinding& spec [[buffer(4)]],uint i [[thread_position_in_grid]]){
    if(status->code||bad[0])return;
    uint body=i?spec.right:spec.left;wrench[body].force.xyz+=forces[i].force.xyz;
    wrench[body].torque.xyz+=forces[i].torque.xyz;
}
kernel void towel_latch(device uint* bad [[buffer(0)]],device MRMetalWorldStatusGPU* status [[buffer(1)]],
                        device uint2* failure [[buffer(2)]],device const float4* receipt [[buffer(3)]],
                        device const float* fraction [[buffer(4)]],device float4* details [[buffer(5)]],constant PadBinding& s [[buffer(6)]],uint i [[thread_position_in_grid]]){
    if(bad[0]&&!status->code){failure[0]=uint2(bad[0],s.substep);details[0]=float4(receipt[0].xy,fraction[0],receipt[2].x);details[1]=receipt[2];status->code=uint(MR_STEP_DEVICE_MECHANICS_REJECTED);
        status->failingSubstep=s.substep;status->failingIndex=MR_INVALID_INDEX;}
    if(status->code&&!bad[0])bad[0]=128;
}
kernel void towel_keep_pose(device const PadMotion* pose [[buffer(0)]],device float4* prior [[buffer(1)]],
                           device const float4* backup [[buffer(2)]],device const uint* bad [[buffer(3)]],
                           uint i [[thread_position_in_grid]]){
    prior[i]=bad[0]?backup[i]:float4(pose[i].start.xyz,1);
}

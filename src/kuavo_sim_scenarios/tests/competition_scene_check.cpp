#include <mujoco/mujoco.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "dexhand/heiman_hand.hpp"

void check(bool value, const std::string& message) {
  if (!value) throw std::runtime_error(message);
}
int id(const mjModel* m, int kind, const char* name) {
  int result = mj_name2id(m, kind, name);
  check(result >= 0, std::string("missing ") + name);
  return result;
}
bool forceContact(const mjModel* m, const mjData* d, int a, int b) {
  for (int i = 0; i < d->ncon; ++i) {
    const auto& c = d->contact[i];
    if ((c.geom1 == a && c.geom2 == b) || (c.geom1 == b && c.geom2 == a)) {
      mjtNum force[6];
      mj_contactForce(m, d, i, force);
      if (force[0] > .001) return true;
    }
  }
  return false;
}

int main(int argc, char** argv) {
  try {
    check(argc == 2, "usage: competition_scene_check scene_box_carry.xml");
    char error[2048] = {};
    mjModel* m = mj_loadXML(argv[1], nullptr, error, sizeof(error));
    check(m != nullptr, error);
    mjData* d = mj_makeData(m);
    check(m->nq == 64 && m->nv == 62 && m->nu == 50, "unexpected robot/box DOFs");
    check(m->opt.integrator == mjINT_IMPLICITFAST && m->opt.cone == mjCONE_ELLIPTIC &&
          m->opt.noslip_iterations == 10 && m->opt.impratio == 10, "solver differs from task2");
    const int box = id(m, mjOBJ_BODY, "carry_box");
    const int boxjoint = id(m, mjOBJ_JOINT, "carry_box_x");
    const int q = m->jnt_qposadr[boxjoint];
    const int v = m->jnt_dofadr[boxjoint];
    const int box_geom = id(m, mjOBJ_GEOM, "carry_box_geom");
    const double half_height = m->geom_size[3*box_geom+2];
    const int top = id(m, mjOBJ_GEOM, "carry_table_top");
    const int target = id(m, mjOBJ_GEOM, "carry_target_table_top");
    const int source_body = id(m, mjOBJ_BODY, "carry_table");
    const int ground = id(m, mjOBJ_GEOM, "floor");
    check(q == 57 && v == 56, "box joint affects robot layout");
    check(std::abs(m->body_mass[box] - .5) < 1e-10, "carton must weigh 0.5 kg");
    for (int axis=0;axis<3;++axis) {
      const double expected[] = {.20,.20,.20};
      check(std::abs(m->geom_size[3*box_geom+axis]-expected[axis])<1e-10,
            "solid box dimensions changed");
    }
    const double friction[] = {1.0,.01,.001};
    for (int i=0;i<3;++i)
      check(std::abs(m->geom_friction[3*box_geom+i]-friction[i])<1e-10,"box friction differs from task2");
    check(std::abs(m->geom_solref[mjNREF*box_geom]-.01)<1e-10 &&
          std::abs(m->geom_solref[mjNREF*box_geom+1]-1)<1e-10,"box solref differs from task2");
    const double solimp[] = {.95,.99,.001};
    for (int i=0;i<3;++i)
      check(std::abs(m->geom_solimp[mjNIMP*box_geom+i]-solimp[i])<1e-10,"box solimp differs from task2");
    // Reproduce the unchanged simulator's clearing of extra object qpos.
    std::fill_n(d->qpos, m->nq, 0.0);
    d->qpos[3] = 1.0;
    mj_forward(m, d);
    check(std::abs(d->xpos[3*box]-.70)<1e-10 &&
          std::abs(d->xpos[3*box+1])<1e-10 &&
          std::abs(d->xpos[3*box+2]-.802)<1e-10,
          "source simulator zero-init must preserve the box's scene position");
    mj_resetData(m,d);
    mj_forward(m, d);
    check(std::abs(d->xpos[3*box+2]-half_height-.602)<1e-10,"box must start 2 mm above tabletop");
    check(std::abs(d->geom_xpos[3*top+2] + .03 - .60) < 1e-9, "wrong table height");
    double dot = 0;
    for (int i=0; i<3; ++i) dot += d->geom_xmat[9*top+3*i] * d->geom_xmat[9*target+3*i];
    check(std::abs(dot) < 1e-8, "tables must be perpendicular");
    auto halfExtent = [&](int g, int axis) {
      double result=0;
      for(int i=0;i<3;++i)
        result+=std::abs(d->geom_xmat[9*g+3*axis+i])*m->geom_size[3*g+i];
      return result;
    };
    const double source_edge=d->geom_xpos[3*top]-halfExtent(top,0);
    const double target_edge=d->geom_xpos[3*target+1]-halfExtent(target,1);
    check(std::abs(source_edge-.45)<1e-8 && std::abs(target_edge-.45)<1e-8,
          "near tabletop edges must be 45 cm from initial base center");
    check(std::abs(source_edge-d->geom_xpos[3*target]-halfExtent(target,0)-.05)<1e-8 &&
          std::abs(target_edge-d->geom_xpos[3*top+1]-halfExtent(top,1)-.05)<1e-8,
          "L tables must retain 5 cm corner gaps without overlap");
    check(std::abs(d->qpos[q+1])<1e-9 && std::abs(d->qpos[q+3]-1)<1e-9,
          "initial box must face robot on the +X centerline");
    check(std::abs(d->geom_xpos[3*box_geom]-halfExtent(box_geom,0)-source_edge-.05)<1e-8,
          "box near face must be 5 cm behind source edge");
    for(int axis=0;axis<2;++axis)
      check(std::abs(d->geom_xpos[3*box_geom+axis]-d->geom_xpos[3*top+axis])+
            halfExtent(box_geom,axis)<=halfExtent(top,axis),"initial box overhangs tabletop");
    for(int i=0;i<d->ncon;++i) {
      const auto& c=d->contact[i];
      const int a=m->geom_bodyid[c.geom1], b=m->geom_bodyid[c.geom2];
      const bool robot_table=(a>0 && a<source_body && b>=source_body && b<box) ||
                             (b>0 && b<source_body && a>=source_body && a<box);
      check(!robot_table || c.dist>=-1e-6,"MJCF initial robot penetrates a table");
    }
    std::cout << "PASS: 45 cm near edges, 5 cm corner gaps, box faces +X, no initial robot/table overlap\n";
    for (int g=0; g<m->ngeom; ++g) {
      if (m->geom_bodyid[g] >= source_body || g == ground) {
        if (m->geom_contype[g] == 0 && m->geom_conaffinity[g] == 0) continue;
        check(m->geom_contype[g] == 1 && m->geom_conaffinity[g] == 11,
              "physical objects must accept robot bits 2/8");
      }
    }
    auto freezeRobot = [&] {
      std::copy_n(m->qpos0, q, d->qpos);
      std::fill_n(d->qvel, v, 0.0);
    };
    auto settle = [&] {
      for (int i=0; i<750; ++i) { freezeRobot(); mj_step(m,d); }
      freezeRobot(); mj_forward(m,d);
    };
    settle();
    check(std::abs(d->xpos[3*box+2] - half_height - .60) < .003 && forceContact(m,d,box_geom,top),
          "box did not settle with load-bearing source-table contact");
    const double initial_x = d->qpos[q];
    for (int i=0; i<100; ++i) {
      freezeRobot(); d->xfrc_applied[6*box] = 20; mj_step(m,d);
    }
    check(d->qpos[q] > initial_x+.02, "box does not move under applied force");
    mj_resetData(m,d); mj_forward(m,d);
    const int site = id(m,mjOBJ_SITE,"carry_place_target");
    for (int axis=0;axis<3;++axis)
      d->qpos[q+axis] = d->site_xpos[3*site+axis] - m->body_pos[3*box+axis];
    d->qpos[q+2] += .002;
    mju_mat2Quat(d->qpos+q+3,d->site_xmat+9*site);
    settle();
    check(std::abs(d->xpos[3*box+2] - half_height - .60) < .003 && forceContact(m,d,box_geom,target),
          "box did not settle on destination at 90 degrees");
    std::cout << "PASS: MuJoCo " << mj_versionString()
              << ", DOFs 64/62/50, task2 contacts/solver, 0.5 kg cubic carton support/movement on both tables\n";

    // Exercise the engine's broad phase, masks and contact solver, not only bit arithmetic.
    int shells=0, tips=0, table_contacts=0, force_contacts=0;
    for (int g=0; g<m->ngeom; ++g) {
      if (m->geom_contype[g] != 8 && m->geom_contype[g] != 2) continue;
      mj_resetData(m,d); mj_forward(m,d);
      for (int axis=0; axis<3; ++axis)
        d->qpos[q+axis] = d->geom_xpos[3*g+axis] - m->geom_pos[3*box_geom+axis] - m->body_pos[3*box+axis];
      mj_forward(m,d);
      bool box_contact=false, box_force=false;
      for(int cg=0;cg<m->ngeom;++cg) if(m->geom_bodyid[cg]==box) {
        box_force=box_force || forceContact(m,d,g,cg);
        for(int c=0;c<d->ncon;++c) {
          const auto& contact=d->contact[c];
          if(((contact.geom1==g && contact.geom2==cg) ||
              (contact.geom2==g && contact.geom1==cg)) && contact.dist<0) box_contact=true;
        }
      }
      check(box_contact, "missing engine robot/box contact for geom "+std::to_string(g));
      force_contacts += box_force;
      if (m->geom_contype[g] == 8) ++shells; else ++tips;
      // Bring this robot geometry to the tabletop, keeping all joints fixed.
      mj_resetData(m,d); mj_forward(m,d);
      for (int axis=0; axis<3; ++axis)
        d->qpos[axis] += d->geom_xpos[3*top+axis] - d->geom_xpos[3*g+axis];
      mj_forward(m,d);
      bool table_contact=false;
      for(int c=0;c<d->ncon;++c) {
        const auto& contact=d->contact[c];
        if(((contact.geom1==g && contact.geom2==top) ||
            (contact.geom2==g && contact.geom1==top)) && contact.dist<0) table_contact=true;
      }
      check(table_contact, "missing engine robot/table contact");
      ++table_contacts;
    }
    check(shells==50 && tips==8, "competition collision shell count changed");
    std::cout << "PASS: all " << shells << " shells and " << tips
              << " fingertips generate box contacts (" << force_contacts
              << " with active constraint force); " << table_contacts << " table contacts\n";
    check(force_contacts > 40, "contact solver did not generate sufficient constraint forces");

    mj_resetData(m,d);
    const char* names[] = {"thumb_j1","thumb_j2","thumb_j3","index_j1","index_j2",
                           "index_j3","middle_j1","middle_j2","little_j1","little_j2","little_j3"};
    int qadr[2][11], vadr[2][11], aadr[2][11];
    for (int side=0; side<2; ++side) for (int i=0; i<11; ++i) {
      const std::string name=std::string(side==0 ? "l_" : "r_")+names[i];
      const int j=id(m,mjOBJ_JOINT,name.c_str());
      qadr[side][i]=m->jnt_qposadr[j]; vadr[side][i]=m->jnt_dofadr[j];
      aadr[side][i]=-1;
      for (int a=0; a<m->nu; ++a) if (m->actuator_trnid[2*a]==j) aadr[side][i]=a;
      check(aadr[side][i]>=0, "finger actuator missing");
    }
    auto addresses = [&](int s) {
      mujoco_node::JointGroupAddress a("hand");
      a.set_qposadr(qadr[s][0],qadr[s][10]).set_qdofadr(vadr[s][0],vadr[s][10])
       .set_ctrladr(aadr[s][0],aadr[s][10]);
      return a;
    };
    mujoco_node::HeimanHand left(m,addresses(0)), right(m,addresses(1));
    // The upstream SG100 implementation approaches its rest pose at startup.
    // Validate explicit open/close tracking below, without assuming a zero target.
    left.writeCallback(d); right.writeCallback(d);
    const std::array<double,11> close={.3,-.15,.6,0,.6,.8,.5,.8,0,.6,.8};
    for (int cycle=0; cycle<2; ++cycle) {
      const std::array<double,11> desired = cycle==0 ? close : std::array<double,11>{};
      left.setJointPositionsRadians(desired); right.setJointPositionsRadians(desired);
      for (int step=0; step<1000; ++step) {
        double hq[2][11],hv[2][11];
        for (int s=0;s<2;++s) for(int i=0;i<11;++i) {hq[s][i]=d->qpos[qadr[s][i]];hv[s][i]=d->qvel[vadr[s][i]];}
        freezeRobot();
        for (int s=0;s<2;++s) for(int i=0;i<11;++i) {d->qpos[qadr[s][i]]=hq[s][i];d->qvel[vadr[s][i]]=hv[s][i];}
        left.writeCallback(d); right.writeCallback(d); mj_step(m,d);
      }
      double max_error=0;
      for (int s=0;s<2;++s) for(int i=0;i<11;++i)
        max_error=std::max(max_error,std::abs(d->qpos[qadr[s][i]]-desired[i]));
      check(max_error<.06,"SG100 open/close physical servo error "+std::to_string(max_error));
      std::cout << "PASS: 22 SG100 joints " << (cycle==0?"close":"open") << ", max tracking error " << max_error << " rad\n";
    }
    mj_deleteData(d); mj_deleteModel(m);
    return 0;
  } catch (const std::exception& e) { std::cerr << "FAIL: " << e.what() << '\n'; return 1; }
}

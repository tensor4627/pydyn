#pragma once
#include <cstddef>
#include <stdexcept>

// Both continuous and Python-interrupted programs advance through this cursor.
// A yielded node is acknowledged only after its host boundary succeeds.
class InstructionCursor {
    std::size_t position_=0;
    bool failed_=false, pending_=false;
public:
    std::size_t position()const{return position_;}
    void reset(){
        if(failed_ || pending_)throw std::runtime_error("Cannot restart an unfinished/failed instruction program");
        position_=0;
    }
    void fail(){failed_=true;}
    void acknowledge(){
        if(failed_ || !pending_)throw std::runtime_error("No resumable instruction boundary");
        pending_=false;++position_;
    }
    template<class Program,class Execute> bool resume(const Program& program,Execute execute){
        if(failed_ || pending_)throw std::runtime_error("Instruction boundary must succeed before resume");
        try {
            while(position_<program.size()){
                if(!execute(program[position_])){pending_=true;return false;}
                ++position_;
            }
            return true;
        }catch(...){failed_=true;throw;}
    }
};

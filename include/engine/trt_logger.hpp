#pragma once 
#include <iostream>
#include <NvInfer.h> 


namespace edge_ai::engine {

class TrtLogger : public nvinfer1::ILogger {
public:
    explicit TrtLogger(Severity min_severity = Severity::kINFO)
        : min_severity_(min_severity) {}

    void log(Severity severity, const char* msg) noexcept override {
        if (severity > min_severity_) return ;

        switch (severity) {
            case Severity::kINTERNAL_ERROR:
            case Severity::kERROR:
                std::cerr << "[TRT ERROR]" << msg << "\n";
                break;
            case Severity::kWARNING:
                std::cout << "[TRT WARNING] " << msg << "\n";
                break;
            case Severity::kINFO:
                std::cout << "[TRT INFO] " << msg << "\n";
                break;
            case Severity::kVERBOSE:
                std::cout << "[TRT VERBOSE] " << msg << "\n";
                break;
        }
    }

    void set_min_severity(Severity severity) noexcept {
        min_severity_ = severity;
    }

private:
    Severity min_severity_;

    };
} // namespace edge_ai::engine
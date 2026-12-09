/*
 * gesture.c
 *
 */
/* Standard Include Files. */
#include <stdint.h>
#include <stdlib.h>
#include <stddef.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

#include <control/mmwave/mmwave.h>
#include "surface.h"
#include "tvmgen_default.h"

extern MmwDemo_MSS_MCB gMmwMssMCB;
extern uint32_t Cycleprofiler_getTimeStamp(void);
extern uint32_t gpioBaseAddrLed, pinNumLed;

float inputVectorFloat[NUM_RANGEBINS_TO_ENQUEUE * NUM_FRAMES_OF_DATA];
float inputVectorFloatTemp[NUM_RANGEBINS_TO_ENQUEUE * NUM_FRAMES_OF_DATA];

float input[NUM_FRAMES_OF_DATA * NUM_RANGEBINS_TO_ENQUEUE] = {0.0};
float output = -1.0;

struct tvmgen_default_inputs inputs = { (void *) &input };
struct tvmgen_default_outputs outputs = { (void *) &output };

//deb_gp
#define FRAME_REF_TIMER_CLOCK_MHZ  40

/**
 *  @b Description
 *  @n
 *      Build feature vector used for nn model inference.
 */
void CreateFeatureVector()
{
    uint32_t i = 0;
    // FIXED (Dec 2): feed the model the SAME numbers the radar sends as its range profile
    //   (TLV 302 = gMmwMssMCB.rangeProfile[0]), which is what all training data was recorded from.
    //   TI's original read gMmwMssMCB.detMatrix[0].data[(bin) * numDopplerBins], but the detection
    //   matrix is range x AZIMUTH (numRangeBins x azimuthFftSize, see dpc.c), so that picked single
    //   cells of a range-azimuth heatmap instead of the range profile.
    uint32_t *rangeProfileData = gMmwMssMCB.rangeProfile[0];
    if (rangeProfileData == NULL) {
        return;   // range profile not enabled: keep the previous input
    }

    // Open up the head of the circular buffer for the new frame of data.
    // FIXED: shift the 4 most recent frames down by one frame slot:
    //        (NUM_FRAMES_OF_DATA - 1) * NUM_RANGEBINS_TO_ENQUEUE values
    //        (TI's original shifted NUM_FRAMES_OF_DATA * (NUM_RANGEBINS_TO_ENQUEUE - 1),
    //         which reads past the end of the array).
    for (i = 0; i < (NUM_FRAMES_OF_DATA - 1) * NUM_RANGEBINS_TO_ENQUEUE; i++) {
        inputVectorFloatTemp[i] = inputVectorFloatTemp[i + NUM_RANGEBINS_TO_ENQUEUE];
    }

    // Now add in the latest frame of data
    // FIXED: the newest frame goes in the last frame slot, starting at
    //        (NUM_FRAMES_OF_DATA - 1) * NUM_RANGEBINS_TO_ENQUEUE
    //        (TI's original started at NUM_FRAMES_OF_DATA * (NUM_RANGEBINS_TO_ENQUEUE - 1) - 1,
    //         which writes past the end of the array and misaligns the frames).
    for (i = 0; i < NUM_RANGEBINS_TO_ENQUEUE; i++) {
        inputVectorFloatTemp[(NUM_FRAMES_OF_DATA - 1) * NUM_RANGEBINS_TO_ENQUEUE + i] = (float) rangeProfileData[i + RANGEBIN_START];
    }

    // Now interleave the frames
    uint32_t j = 0;
    uint32_t k = 0;
    for (i = 0; i < NUM_FRAMES_OF_DATA * NUM_RANGEBINS_TO_ENQUEUE; i++) {
        inputVectorFloat[i] = inputVectorFloatTemp[k * NUM_RANGEBINS_TO_ENQUEUE + j];
        if (k == NUM_FRAMES_OF_DATA-1) {
            k = 0;
            j++;
        }
        else
            k++;
    }
    // copy to pointer for input into model
    memcpy(inputs.input_1, inputVectorFloat, sizeof(inputVectorFloat));
}

//deb_gp
float Inference()
{
#ifdef benchTime
    int end_time, start_time;
    start_time = Cycleprofiler_getTimeStamp();
#endif

    CreateFeatureVector();                      // create the formatted input for the model

#ifdef benchTime
    end_time = Cycleprofiler_getTimeStamp();
    // benchmark the model calculation. approx 600uS for model execution
    DebugP_log("CreateFeatureVector(us): %.2f \n", (float)(end_time-start_time)/FRAME_REF_TIMER_CLOCK_MHZ);
#endif
    // call the model for inference output.
#ifdef benchTime
    GPIO_pinWriteHigh(gpioBaseAddrLed, pinNumLed);
    start_time = Cycleprofiler_getTimeStamp();
#endif

    tvmgen_default_run(&inputs, &outputs);      //run the model

#ifdef benchTime
    end_time = Cycleprofiler_getTimeStamp();
    GPIO_pinWriteLow(gpioBaseAddrLed, pinNumLed);
    // benchmark the model calculation. approx 600uS for model execution
    DebugP_log("Model time(us): %.2f \n\n", (float)(end_time-start_time)/FRAME_REF_TIMER_CLOCK_MHZ);
#endif

    return output;          // with the sidewalk/road model: near 0 = SIDEWALK, near 1 = ROAD
}

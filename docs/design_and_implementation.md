[Click here](../README.md) to view the README.

## Design and implementation

The design of this application is minimalistic to get started with code examples on PSOC&trade; Edge MCU devices. All PSOC&trade; Edge E84 MCU applications have a dual-CPU three-project structure to develop code for the CM33 and CM55 cores. The CM33 core has two separate projects for the secure processing environment (SPE) and non-secure processing environment (NSPE). A project folder consists of various subfolders, each denoting a specific aspect of the project. The three project folders are as follows:

**Table 1. Application projects**

Project | Description
--------|------------------------
*proj_cm33_s* | Project for CM33 secure processing environment (SPE)
*proj_cm33_ns* | Project for CM33 non-secure processing environment (NSPE)
*proj_cm55* | CM55 project

In this code example, the CM55 CPU is the primary CPU, which is responsible to initialize the system. To avoid any access to uninitialized hardware, CM33 waits for CM55 to complete the system initialization by waiting for an IPC command. This code example handles four types of IPC commands:

- `IPC_CMD_INIT`: CM33 waits for this command to initialize
- `IPC_CMD_START`: CM33 waits for this command to enable a watchdog timer and the Crypto block
- `IPC_CMD_STOP`: CM33 waits for this command to disable a watchdog timer and the Crypto block
- `IPC_CMD_STATUS`: This command is set by the MCWDT interrupt, which signals that a random number is ready to be sent to CM55

The CM33 CPU uses a multi-counter watchdog timer (MCWDT) to periodically generate a 32-bit random number using the crypto block and sends it to the CM55 CPU.

The CM55 CPU checks if the kit button is pressed. When the first button press is detected, CM55 informs CM33 to start creating random numbers. When the next button press detected, CM55 instructs CM33 to stop creating random numbers. When CM55 receives a message from CM33, it parses it, and prints the random number to the terminal.

**Figure 1. Firmware flowchart**

![](../images/flowchart.png)

To avoid contention for acquiring the system bus for sending data between the cores, a full-duplex model of IPC is used in this application. This is implemented using two channel structures and two interrupt structures. For more details on IPC common usage models, see [PSOC&trade; Edge E84 architecture reference manual](https://www.infineon.com/products/microcontroller/32-bit-psoc-arm-cortex/32-bit-psoc-edge-arm/psoc-edge-e84#Documents).